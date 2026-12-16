"""Run one ScholarTree research workflow and export its report."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import ScriptedMockLLMClient
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus


async def run(args: argparse.Namespace) -> dict:
    bus = MCPToolBus(mode=args.mcp_mode)
    client = (
        ScriptedMockLLMClient(simulate_invalid_action=args.record_trajectories)
        if args.mock
        else None
    )
    if args.mode == "flat":
        return await run_flat_baseline(args.topic, llm_client=client, tool_bus=bus)
    checkpoint = args.checkpoint_db
    if args.thread_id and checkpoint is None:
        checkpoint = str(Settings().checkpoint_db)
    thread_id = args.thread_id or (uuid4().hex if checkpoint else None)
    if thread_id:
        print(f"Checkpoint thread {thread_id} in {checkpoint}", flush=True)
    report = await run_scholartree(
        args.topic,
        llm_client=client,
        tool_bus=bus,
        checkpoint_db=checkpoint,
        thread_id=thread_id,
        record_trajectories=args.record_trajectories,
    )
    return report.model_dump(mode="json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--mode", choices=("het", "flat"), default="het")
    parser.add_argument("--mcp-mode", choices=("in_process", "stdio"), default="in_process")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--record-trajectories", action="store_true")
    parser.add_argument("--thread-id")
    parser.add_argument("--checkpoint-db")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "flat" and (args.record_trajectories or args.thread_id or args.checkpoint_db):
        parser.error("Trajectory recording and checkpointing require --mode het.")
    report = asyncio.run(run(args))
    output = (args.output or Path(f"outputs/{args.mode}_report.json")).with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(report["markdown"], encoding="utf-8")
    print(f"Wrote {output} and {output.with_suffix('.md')}")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
