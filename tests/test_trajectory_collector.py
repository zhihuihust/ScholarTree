import asyncio
import json
import subprocess
import sys
import unicodedata
from argparse import Namespace
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from scholartree.agent.het_controller import TrajectoryRecord
from scholartree.agent.llm_client import ScriptedMockLLMClient
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import ControllerAction
from scripts import collect_trajectories
from scripts.prepare_sft_dpo import prepare_datasets
from scripts.run_eval import evaluate

_ROOT = Path(__file__).resolve().parents[1]


def _read_topics(split):
    return json.loads((_ROOT / f"data/{split}_topics.json").read_text(encoding="utf-8"))


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def test_topics_are_stratified_and_disjoint():
    train = _read_topics("train")
    evaluation = _read_topics("eval")
    for split, rows, domains, languages in (
        ("train", train, (30, 15, 5), (35, 15)),
        ("eval", evaluation, (10, 7, 3), (14, 6)),
    ):
        assert Counter(row["domain"] for row in rows) == dict(
            zip(("qasper_nlp", "agent_systems", "medical_ai"), domains, strict=True)
        )
        assert Counter(row["language"] for row in rows) == dict(
            zip(("en", "zh"), languages, strict=True)
        )
        assert {row["id"] for row in rows} == {
            f"{split}_{index:03d}" for index in range(1, len(rows) + 1)
        }
        assert all(_normalize(row["topic"]) for row in rows)
    assert len({_normalize(row["topic"]) for row in train + evaluation}) == 70
    assert len({row["id"] for row in train + evaluation}) == 70


def _read_records(path):
    return [TrajectoryRecord.model_validate_json(line) for line in path.read_bytes().splitlines()]


def _run_cli(*args):
    return subprocess.check_output(
        [sys.executable, *map(str, args)], cwd=_ROOT, text=True, timeout=40
    )


def _summary(stdout):
    return json.loads(stdout.splitlines()[-1].removeprefix("Summary "))


def test_mock_collection_resumes_and_exports(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDING_BACKEND", "bge-m3")
    monkeypatch.setenv("RERANKER_BACKEND", "bge-reranker")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "unused_live_index"))
    train = _read_topics("train")
    topics = tmp_path / "topics.json"
    topics.write_text(json.dumps([train[0], train[21], train[-1]]), encoding="utf-8")
    log, state = tmp_path / "nested/log.jsonl", tmp_path / "checkpoint/state.json"
    args = [
        "scripts/collect_trajectories.py",
        "--mock",
        "--limit",
        "2",
        "--concurrency",
        "2",
        "--topics-file",
        topics,
        "--trajectories",
        log,
        "--state-file",
        state,
    ]

    summary = _summary(_run_cli(*args))
    original = log.read_bytes()
    records = _read_records(log)
    assert summary["completed"] == 2
    assert summary["skipped"] == summary["failed"] == 0
    valid = sum(record.is_valid for record in records)
    assert summary["valid_records"] == valid > 0
    assert summary["invalid_records"] == sum(not record.is_valid for record in records) == 2
    assert summary["total_tokens"] >= sum(record.token_usage for record in records)
    assert {record.topic for record in records} == {train[0]["topic"], train[21]["topic"]}
    assert any(
        "Write sub-topics, evidence claims and summaries in Chinese" in record.system_prompt
        for record in records
        if record.topic == train[21]["topic"]
    )
    assert set(json.loads(state.read_bytes())["completed_topic_ids"]) == {
        train[0]["id"],
        train[21]["id"],
    }

    summary = _summary(_run_cli(*args))
    assert summary["skipped"] == 2
    assert all(value == 0 for key, value in summary.items() if key != "skipped")
    assert log.read_bytes() == original
    assert not (tmp_path / "unused_live_index").exists()
    counts = prepare_datasets(log, tmp_path / "export")
    assert counts["sft"] == valid
    assert counts["dpo"] == 2


@pytest.mark.asyncio
async def test_failed_topic_is_retried_and_interrupted_append_is_rolled_back(tmp_path, monkeypatch):
    topics = [
        collect_trajectories.Topic(id=row["id"], topic=row["topic"], language=row["language"])
        for row in _read_topics("train")[:2]
    ]
    log, checkpoint = tmp_path / "log.jsonl", tmp_path / "state.json"
    args = Namespace(
        mock=True,
        trajectories=log,
        state_file=checkpoint,
        concurrency=2,
        mcp_mode="in_process",
        max_depth=0,
    )
    run = collect_trajectories.run_scholartree
    started = []
    both_started = asyncio.Event()

    async def fail_one(topic, **kwargs):
        started.append(topic)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)
        report = await run(topic, **kwargs)
        if topic == topics[0].topic:
            raise RuntimeError("simulated failure after staging")
        return report

    monkeypatch.setattr(collect_trajectories, "run_scholartree", fail_one)
    first = await collect_trajectories.collect(args, topics)
    assert len(started) == 2
    assert first["completed"] == first["failed"] == 1
    assert {record.topic for record in _read_records(log)} == {topics[1].topic}
    prefix = log.read_bytes()

    # Simulate a process dying after starting the next append and before publishing its ID.
    state = json.loads(checkpoint.read_bytes())
    state["pending_offset"] = len(prefix)
    checkpoint.write_text(json.dumps(state), encoding="utf-8")
    with log.open("ab") as stream:
        stream.write(b'{"partial":')
    monkeypatch.setattr(collect_trajectories, "run_scholartree", run)

    second = await collect_trajectories.collect(args, topics)
    assert second["completed"] == second["skipped"] == 1
    assert second["failed"] == 0
    assert log.read_bytes().startswith(prefix)
    records = _read_records(log)
    assert {record.topic for record in records} == {topic.topic for topic in topics}
    assert all(record.depth == 0 for record in records)
    assert json.loads(checkpoint.read_bytes())["pending_offset"] is None

    counts = prepare_datasets(log, tmp_path / "fallback", fallback_dpo_pairs=2)
    assert counts["dpo"] == counts["synthetic_dpo"] == 2
    pairs = json.loads((tmp_path / "fallback/dpo_train.json").read_bytes())
    for pair in pairs:
        ControllerAction.model_validate_json(pair["chosen"]["value"])
        with pytest.raises(ValidationError):
            ControllerAction.model_validate_json(pair["rejected"]["value"])


@pytest.mark.asyncio
async def test_three_way_eval_routes_qwen_to_controller_only(tmp_path):
    calls = []
    mock = ScriptedMockLLMClient()

    async def student(messages):
        calls.append(messages[0]["content"])
        response = await mock.acomplete(messages)
        return response.content

    topic = _read_topics("eval")[-1]
    evaluation = await evaluate(
        [topic, "existing string topic"],
        llm_client=mock,
        qwen_client=ScriptedMockLLMClient(student),
        tool_bus=MCPToolBus.for_sample_index(tmp_path / "index"),
        concurrency=2,
    )
    assert calls and all(call.startswith("HET controller") for call in calls)
    assert [result["topic"] for result in evaluation["results"]] == [
        topic["topic"],
        "existing string topic",
    ]
    assert evaluation["results"][0]["id"] == topic["id"]
    assert evaluation["results"][0]["language"] == "zh"
    for mode, aggregate in evaluation["aggregate"].items():
        metrics = [result[mode]["metrics"] for result in evaluation["results"]]
        assert aggregate["tokens_per_tool_call"] == pytest.approx(
            sum(row["total_tokens"] / row["total_tool_calls"] for row in metrics) / len(metrics)
        )
    assert evaluation["comparisons_vs_flat"]["het_qwen"] == evaluation["comparisons_vs_flat"]["het"]
