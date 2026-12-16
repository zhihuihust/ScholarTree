"""Collect controller trajectories with bounded concurrency and topic-level resume."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, TypeAdapter, field_validator

from scholartree.agent._mock_zh import ChineseScriptedMockLLMClient
from scholartree.agent.graph import run_scholartree
from scholartree.agent.het_controller import TrajectoryRecord
from scholartree.agent.llm_client import OpenAICompatibleClient, ScriptedMockLLMClient
from scholartree.mcp_server.client import MCPToolBus


class Topic(BaseModel):
    id: str
    topic: str
    language: Literal["en", "zh"] = "en"

    @field_validator("id", "topic")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Topic ID and text must be non-blank.")
        return value.strip()


class CollectionState(BaseModel):
    trajectories: Path
    mock: bool
    completed_topic_ids: list[str] = Field(default_factory=list)
    pending_offset: int | None = None


def _save_state(path: Path, state: CollectionState) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="wb", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((state.model_dump_json(indent=2) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _load_state(path: Path, trajectories: Path, mock: bool) -> CollectionState:
    if not path.exists():
        return CollectionState(trajectories=trajectories, mock=mock)
    state = CollectionState.model_validate_json(path.read_bytes())
    if state.trajectories != trajectories or state.mock != mock:
        raise ValueError("Use the same trajectories path and mock setting as the checkpoint.")
    if state.completed_topic_ids and not trajectories.is_file():
        raise ValueError("The checkpoint lists completed topics but its trajectory log is missing.")
    if state.pending_offset is not None:
        # An interrupted append may have written part or all of an uncommitted topic.
        with trajectories.open("r+b") as stream:
            if not 0 <= state.pending_offset <= stream.seek(0, os.SEEK_END):
                raise ValueError("The checkpoint offset is outside the trajectory log.")
            stream.truncate(state.pending_offset)
            stream.flush()
            os.fsync(stream.fileno())
        state.pending_offset = None
        _save_state(path, state)
    return state


def _commit_topic(path: Path, state: CollectionState, topic_id: str, payload: bytes) -> None:
    with state.trajectories.open("a+b") as stream:
        offset = stream.seek(0, os.SEEK_END)
        state.pending_offset = offset
        _save_state(path, state)
        if offset:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    state.completed_topic_ids.append(topic_id)
    state.pending_offset = None
    _save_state(path, state)


async def collect(args: argparse.Namespace, topics: list[Topic]) -> dict[str, int]:
    trajectories = args.trajectories.resolve()
    state_path = args.state_file.resolve()
    if trajectories == state_path:
        raise ValueError("The trajectory log and checkpoint must use different paths.")
    trajectories.parent.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(
        completed=0, skipped=0, failed=0, valid_records=0, invalid_records=0, total_tokens=0
    )

    locks = sorted({f"{trajectories}.lock", f"{state_path}.lock"})
    if {str(trajectories), str(state_path)}.intersection(locks):
        raise ValueError("Output paths must not use the other file's lock path.")
    with FileLock(locks[0], timeout=0), FileLock(locks[1], timeout=0):
        state = _load_state(state_path, trajectories, args.mock)
        completed_ids = set(state.completed_topic_ids)
        pending = [topic for topic in topics if topic.id not in completed_ids]
        counts["skipped"] = len(topics) - len(pending)
        print(f"Selected {len(topics)} topics, skipped {counts['skipped']}.", flush=True)
        if not pending:
            return counts

        semaphore = asyncio.Semaphore(args.concurrency)
        with TemporaryDirectory(prefix="scholartree-collect-") as temp_dir:
            scratch = Path(temp_dir)
            bus = (
                MCPToolBus.for_sample_index(scratch / "index", args.mcp_mode)
                if args.mock
                else MCPToolBus(mode=args.mcp_mode)
            )
            teacher = (
                ScriptedMockLLMClient(simulate_invalid_action=True)
                if args.mock
                else OpenAICompatibleClient(thinking=args.thinking)
            )

            async def run_topic(number: int, topic: Topic) -> None:
                async with semaphore:
                    print(f"Starting {topic.id}: {topic.topic}", flush=True)
                    log = scratch / f"{number}.jsonl"
                    topic_client = teacher
                    if args.mock and topic.language == "zh":
                        topic_client = ChineseScriptedMockLLMClient(simulate_invalid_action=True)
                    try:
                        report = await run_scholartree(
                            topic.topic,
                            llm_client=topic_client,
                            tool_bus=bus,
                            record_trajectories=True,
                            trajectory_log_path=log,
                            max_depth=args.max_depth,
                            language=topic.language,
                        )
                        payload = log.read_bytes()
                        records = [
                            TrajectoryRecord.model_validate_json(line)
                            for line in payload.splitlines()
                        ]
                        valid = sum(record.is_valid for record in records)
                        if not valid:
                            raise ValueError("The topic produced no valid controller actions.")
                    except Exception as error:
                        counts["failed"] += 1
                        finished = counts["completed"] + counts["failed"]
                        print(
                            f"[{finished}/{len(pending)}] Failed {topic.id}: {error}",
                            flush=True,
                        )
                        return

                    _commit_topic(state_path, state, topic.id, payload)
                    counts["completed"] += 1
                    counts["valid_records"] += valid
                    counts["invalid_records"] += len(records) - valid
                    counts["total_tokens"] += report.metrics["total_tokens"]
                    finished = counts["completed"] + counts["failed"]
                    print(
                        f"[{finished}/{len(pending)}] Completed {topic.id}. "
                        f"valid_records={counts['valid_records']} "
                        f"invalid_records={counts['invalid_records']}",
                        flush=True,
                    )

            try:
                async with asyncio.TaskGroup() as tasks:
                    for number, topic in enumerate(pending):
                        tasks.create_task(run_topic(number, topic))
            finally:
                if isinstance(teacher, OpenAICompatibleClient):
                    await teacher.aclose()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topics-file", type=Path, default=Path("data/train_topics.json"))
    parser.add_argument(
        "--trajectories", type=Path, default=Path("data/trajectories/het_trajectories.jsonl")
    )
    parser.add_argument(
        "--state-file", type=Path, default=Path("data/trajectories/collect_state.json")
    )
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Select the first N topics before resuming")
    parser.add_argument("--mcp-mode", choices=("in_process", "stdio"), default="in_process")
    parser.add_argument("--mock", action="store_true")
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--disable-thinking", dest="thinking", action="store_const", const="disabled"
    )
    thinking.add_argument(
        "--enable-thinking", dest="thinking", action="store_const", const="enabled"
    )
    parser.set_defaults(thinking="disabled")
    args = parser.parse_args()
    if args.concurrency < 1 or args.max_depth < 0 or (args.limit is not None and args.limit < 0):
        parser.error("Concurrency must be positive and depth and limit must be non-negative.")

    try:
        topics = TypeAdapter(list[Topic]).validate_json(args.topics_file.read_bytes())
        if not topics or len({topic.id for topic in topics}) != len(topics):
            raise ValueError("Provide a non-empty topic list with unique IDs.")
        counts = asyncio.run(collect(args, topics[: args.limit]))
    except (OSError, ValueError, Timeout) as error:
        parser.exit(1, f"{error}\n")
    print("Summary " + json.dumps(counts), flush=True)
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
