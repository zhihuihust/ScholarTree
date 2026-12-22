"""Benchmark Flat, HET-API and an optional vLLM-backed HET controller."""

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any, Literal, NotRequired, TypedDict

from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import (
    AsyncLLMClient,
    OpenAICompatibleClient,
    ScriptedMockLLMClient,
    use_client,
)
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.mcp_server.client import MCPToolBus

DEFAULT_TOPICS = [
    "Compare LLM coding agents on SWE-bench Verified and token cost",
    "Compare SWE-agent, Agentless and OpenHands on SWE-bench Lite resolve rate and API cost",
    "Compare AutoSurvey and Self-RAG on citation quality and retrieval decisions",
    "How do RAPTOR and Self-RAG organize retrieval and evaluate generated answers?",
]
_METRICS = (
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tool_calls",
    "valid_citation_rate",
    "citation_coverage",
)
_LABELS = {"flat": "Flat", "het": "HET-API", "het_qwen": "HET-Qwen3-8B"}


class EvalTopic(TypedDict):
    topic: str
    language: Literal["en", "zh"]
    id: NotRequired[str]
    domain: NotRequired[str]


def _parse_topics(topics: Sequence[str | dict[str, Any]]) -> list[EvalTopic]:
    entries = []
    for item in topics:
        entry = {"topic": item} if isinstance(item, str) else item
        if not isinstance(entry, dict):
            raise ValueError("Each topic must be a string or an object with a 'topic' field.")
        topic, language = entry.get("topic"), entry.get("language", "en")
        if not isinstance(topic, str) or not topic.strip() or language not in ("en", "zh"):
            raise ValueError("Provide non-blank topic text and use 'en' or 'zh' for language.")
        normalized: EvalTopic = {"topic": topic.strip(), "language": language}
        for key in ("id", "domain"):
            if isinstance(value := entry.get(key), str):
                normalized[key] = value
        entries.append(normalized)
    if not entries:
        raise ValueError("Provide at least one topic.")
    return entries


def _reduction(flat: float, het: float) -> float:
    return 100 * (flat - het) / flat if flat else 0.0


def _tokens_per_tool_call(metrics: dict[str, Any]) -> float | None:
    calls = metrics["total_tool_calls"]
    return metrics["total_tokens"] / calls if calls else None


def _per_step_reduction(flat: float | None, het: float | None) -> float | None:
    return _reduction(flat, het) if flat and het is not None else None


async def evaluate(
    topics: Sequence[str | dict[str, Any]],
    *,
    llm_client: AsyncLLMClient | None = None,
    qwen_client: AsyncLLMClient | None = None,
    tool_bus: MCPToolBus | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    entries = _parse_topics(topics)
    if concurrency < 1:
        raise ValueError("Concurrency must be positive.")
    bus = tool_bus or MCPToolBus()
    semaphore = asyncio.Semaphore(concurrency)
    modes = ("flat", "het") if qwen_client is None else ("flat", "het", "het_qwen")

    async with use_client(llm_client) as client:

        async def run_topic(entry: EvalTopic) -> dict[str, Any]:
            async with semaphore:
                topic, language = entry["topic"], entry["language"]
                options = dict(llm_client=client, tool_bus=bus, language=language)
                het_options = (
                    {**options, "enable_blackboard": False}
                    if qwen_client is not None
                    else options
                )
                flat = await run_flat_baseline(topic, **options)
                het = await run_scholartree(topic, **het_options)
                row = {**entry, "flat": flat, "het": het.model_dump(mode="json")}
                if qwen_client is not None:
                    qwen = await run_scholartree(
                        topic, **het_options, controller_llm_client=qwen_client
                    )
                    row["het_qwen"] = qwen.model_dump(mode="json")
                for mode in modes:
                    metrics = row[mode]["metrics"]
                    metrics["tokens_per_tool_call"] = _tokens_per_tool_call(metrics)
                row["token_reduction_pct"] = _reduction(
                    flat["metrics"]["total_tokens"], het.metrics["total_tokens"]
                )
                return row

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run_topic(entry)) for entry in entries]
    results = [task.result() for task in tasks]

    aggregate = {}
    for mode in modes:
        metrics = [row[mode]["metrics"] for row in results]
        ratios = [
            row["tokens_per_tool_call"]
            for row in metrics
            if row["tokens_per_tool_call"] is not None
        ]
        aggregate[mode] = {
            **{key: mean(row[key] for row in metrics) for key in _METRICS},
            "tokens_per_tool_call": mean(ratios) if ratios else None,
        }
    flat = aggregate["flat"]
    comparisons = {
        mode: {
            "token_reduction_pct": _reduction(
                flat["total_tokens"], aggregate[mode]["total_tokens"]
            ),
            "per_step_token_reduction_pct": _per_step_reduction(
                flat["tokens_per_tool_call"], aggregate[mode]["tokens_per_tool_call"]
            ),
        }
        for mode in modes[1:]
    }
    return {
        "results": results,
        "aggregate": aggregate,
        "comparisons_vs_flat": comparisons,
        **comparisons["het"],
        "token_accounting": (
            "mock_character_estimate"
            if isinstance(llm_client, ScriptedMockLLMClient)
            else "provider_usage_with_estimate_if_missing"
        ),
    }


def _format(value: int | float | None, spec: str) -> str:
    return "N/A" if value is None else format(value, spec)


def markdown_report(evaluation: dict[str, Any]) -> str:
    aggregate = evaluation["aggregate"]
    modes = aggregate.keys()
    labels = [_LABELS[mode] for mode in modes]
    lines = ["# ScholarTree ablation", "", "| Metric | " + " | ".join(labels) + " |"]
    lines.append("| --- |" + " ---: |" * len(modes))
    for label, key, fmt in (
        ("Avg Total Tokens", "total_tokens", ",.1f"),
        ("Avg Tokens / Tool Call", "tokens_per_tool_call", ",.1f"),
        ("Avg Tool Calls", "total_tool_calls", ".2f"),
        ("Valid Citation Rate", "valid_citation_rate", ".1%"),
        ("Citation Coverage", "citation_coverage", ".1%"),
    ):
        cells = (_format(aggregate[mode][key], fmt) for mode in modes)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    comparisons = evaluation["comparisons_vs_flat"]
    for label, key in (
        ("Token Reduction %", "token_reduction_pct"),
        ("Per-Step Token Reduction %", "per_step_token_reduction_pct"),
    ):
        cells = [
            "N/A" if metrics[key] is None else f"{metrics[key]:.1f}%"
            for metrics in comparisons.values()
        ]
        lines.append(f"| {label} | Reference | " + " | ".join(cells) + " |")
    headings = [name for label in labels for name in (f"{label} tokens", f"{label} tokens/call")]
    headings.extend(f"{_LABELS[mode]} token reduction" for mode in comparisons)
    lines += [
        "",
        f"Token accounting uses `{evaluation['token_accounting']}`.",
        "",
        "Tokens per tool call divides end-to-end tokens by tool calls, including reconciliation.",
        "The aggregate averages topic ratios with at least one tool call.",
        "",
        "## Per-topic results",
        "",
        "| Topic | " + " | ".join(headings) + " |",
        "| --- |" + " ---: |" * len(headings),
    ]
    for row in evaluation["results"]:
        topic = " ".join(row["topic"].splitlines()).replace("|", "\\|")
        cells = []
        for mode in modes:
            metrics = row[mode]["metrics"]
            cells.extend(
                [f"{metrics['total_tokens']:,}", _format(metrics["tokens_per_tool_call"], ",.1f")]
            )
        flat_tokens = row["flat"]["metrics"]["total_tokens"]
        for mode in comparisons:
            reduction = _reduction(flat_tokens, row[mode]["metrics"]["total_tokens"])
            cells.append(f"{reduction:.1f}%")
        lines.append(f"| {topic} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


async def _run(args: argparse.Namespace, topics: Sequence[str | dict[str, Any]]) -> dict[str, Any]:
    qwen = None
    if args.qwen_base_url or args.qwen_model:
        qwen = (
            ScriptedMockLLMClient()
            if args.mock
            else OpenAICompatibleClient(
                api_key=os.getenv("QWEN_API_KEY", "EMPTY"),
                base_url=args.qwen_base_url,
                model=args.qwen_model or "scholartree-qwen3-8b",
            )
        )
    with TemporaryDirectory(prefix="scholartree-eval-") if args.mock else nullcontext() as scratch:
        try:
            bus = (
                MCPToolBus.for_sample_index(Path(scratch) / "index", args.mcp_mode)
                if scratch is not None
                else MCPToolBus(mode=args.mcp_mode)
            )
            return await evaluate(
                topics,
                llm_client=ScriptedMockLLMClient() if args.mock else None,
                qwen_client=qwen,
                tool_bus=bus,
                concurrency=args.concurrency,
            )
        finally:
            if isinstance(qwen, OpenAICompatibleClient):
                await qwen.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mcp-mode", choices=("in_process", "stdio"), default="in_process")
    parser.add_argument("--topics-file", type=Path, help="JSON array of strings or topic objects")
    parser.add_argument("--limit", type=int, help="Evaluate the first N topics")
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum topics in flight")
    parser.add_argument("--qwen-base-url", help="Enable HET-Qwen with this vLLM OpenAI /v1 URL")
    parser.add_argument("--qwen-model", help="Served model name (default scholartree-qwen3-8b)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--concurrency and --limit must be positive.")
    if args.qwen_model and not (args.mock or args.qwen_base_url):
        parser.error("--qwen-model requires --qwen-base-url in live mode.")
    topics = DEFAULT_TOPICS
    try:
        if args.topics_file:
            topics = json.loads(args.topics_file.read_text(encoding="utf-8"))
            if isinstance(topics, dict):
                topics = topics.get("topics")
            if not isinstance(topics, list):
                raise ValueError("--topics-file must contain a list of topics or a 'topics' list.")
        evaluation = asyncio.run(_run(args, topics[: args.limit]))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    report = markdown_report(evaluation)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in evaluation.items() if key != "results"}
    summary["topic_count"] = len(evaluation["results"])
    for name, data in (("eval_report.json", evaluation), ("eval_summary.json", summary)):
        (args.output_dir / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    (args.output_dir / "eval_report.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
