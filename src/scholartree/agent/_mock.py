"""Deterministic research policy for the bundled offline corpus."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from scholartree.mcp_server.scholar_server import _canonical_benchmark

from .het_controller import RETRY_PREFIX, observed_chunks
from .llm_client import Messages

_BRANCHES = ("benchmark results and metrics", "methods and limitations")
_FOCUSES = (
    ("reported results", "evaluation splits", "quantitative comparison"),
    ("methods and design", "representative mechanisms", "limitations and provenance"),
)


def _tool(query: str, reasoning: str) -> dict[str, Any]:
    return {
        "action_type": "ToolCall",
        "reasoning": reasoning,
        "tool_name": "hybrid_search_fulltext",
        "tool_args": {"query": query, "top_k": 10},
    }


def _value(text: str) -> str | int | float:
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if re.fullmatch(r"[-+]?\d+\.\d+", text):
        return float(text)
    return text


def _describe_measurements(metrics: dict[str, Any]) -> str:
    measurements = ", ".join(
        f"{key} {value}" for key, value in metrics.items() if key not in {"benchmark", "method"}
    )
    return f"On {metrics['benchmark']}, {metrics['method']} reports {measurements}"


def _table_evidence(
    source: dict[str, Any], describe: Callable[[dict[str, Any]], str] = _describe_measurements
) -> list[dict[str, Any]]:
    rows = [line for line in source["content"].splitlines() if line.startswith("|")]
    if len(rows) < 3:
        return []
    columns = [cell.strip().casefold() for cell in rows[0].strip("|").split("|")]
    result = []
    for row in rows[2:]:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if len(cells) != len(columns):
            continue
        metrics = {key: _value(value) for key, value in zip(columns, cells, strict=True) if value}
        if "benchmark" not in metrics or "method" not in metrics:
            continue
        if metrics.get("model"):
            # Keep distinct model configurations separate during reconciliation.
            metrics["method"] = f"{metrics['method']} ({metrics['model']})"
        result.append(
            {
                "claim": describe(metrics),
                "paper_id": source["paper_id"],
                "source_chunk_id": source["chunk_id"],
                "source_quote": row,
                "metric_table": metrics,
            }
        )
    return result


def _leaf(observations: list[dict[str, Any]], branch_index: int = 0) -> dict[str, Any]:
    evidence: dict[tuple[str, str, str], dict[str, Any]] = {}
    selected = set()
    for observation in observations:
        sources = list(observed_chunks([observation]).values())
        tables = [source for source in sources if source.get("chunk_type") == "table"]
        passages = [source for source in sources if source.get("chunk_type") == "text"]
        ranked = tables if branch_index == 0 else tables[1:] + tables[:1]
        table = next((source for source in ranked if source["chunk_id"] not in selected), None)
        ranked = passages if branch_index == 0 else passages[1:] + passages[:1]
        passage = next((source for source in ranked if source["chunk_id"] not in selected), None)
        items = _table_evidence(table) if table else []
        if passage:
            match = re.search(r"[^.!?]+(?:[.!?](?=\s|$)|$)", passage["content"].strip())
            excerpt = match[0].strip() if match else passage["content"].strip()[:240]
            items.append(
                {
                    "claim": excerpt.rstrip(".!?"),
                    "paper_id": passage["paper_id"],
                    "source_chunk_id": passage["chunk_id"],
                    "source_quote": excerpt,
                }
            )
        for item in items:
            key = (item["paper_id"], item["source_chunk_id"], item["claim"])
            evidence.setdefault(key, item)
            selected.add(item["source_chunk_id"])
    items = list(evidence.values())
    return {
        "action_type": "ConfirmLeaf",
        "reasoning": "Compress the retrieved observations into citable evidence.",
        "summary_h": ". ".join(item["claim"] for item in items[:2]) or "No citable passages found.",
        "extracted_evidence": items,
    }


def _rows(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in evidence if item["metric_table"]]


def _markers(entries: list[dict[str, Any]]) -> str:
    return "".join(f"[{index}]" for index in dict.fromkeys(item["index"] for item in entries))


def _focus_papers(topic: str) -> tuple[str, ...]:
    topic = topic.casefold()
    if any(term in topic for term in ("swe-bench", "coding agent", "代码 agent", "代码智能体")):
        return "2407.01489", "2405.15793", "2407.16741"
    if any(term in topic for term in ("raptor", "self-rag", "rag", "检索增强")):
        return "2401.18059", "2310.11511", "2406.10252"
    if any(term in topic for term in ("autosurvey", "survey", "综述")):
        return "2406.10252", "2310.11511", "2401.18059"
    return ()


def _passages(entries: list[dict[str, Any]], topic: str) -> list[dict[str, Any]]:
    by_paper = {}
    for item in entries:
        if not item["metric_table"]:
            current = by_paper.get(item["paper_id"])
            if current is None or "::sec_2" in item["source_chunk_id"]:
                by_paper[item["paper_id"]] = item
    focused = [by_paper.pop(paper) for paper in _focus_papers(topic) if paper in by_paper]
    if focused:
        return focused
    return list(by_paper.values())


def _comparison(
    rows: list[dict[str, Any]], topic: str, *, chinese: bool = False
) -> tuple[str, str, list[tuple[dict[str, Any], float]]]:
    groups: dict[tuple[str, str], dict[str, tuple[dict[str, Any], float]]] = {}
    rate = "解决率 (%)" if chinese else "resolve rate (%)"
    preferred = (
        (rate, "引用 f1 (%，推算)", "引用 f1", "pass@1 (%)")
        if chinese
        else (rate, "citation f1 (%, derived)", "citation f1", "pass@1 (%)")
    )
    for item in rows:
        metrics = item["metric_table"]
        values = {key: metrics[key] for key in preferred if key in metrics}
        if metrics.get("unit") == "%" and metrics.get("metric") == "Resolve rate":
            values[rate] = metrics.get("score")
        for key, value in values.items():
            if isinstance(value, (int, float)):
                methods = groups.setdefault((metrics["benchmark"], key), {})
                methods.setdefault(metrics["method"], (item, value))
    candidates = [(key, values) for key, values in groups.items() if len(values) >= 2]
    if not candidates:
        return "", "", []
    benchmark, metric = max(
        candidates,
        key=lambda entry: (
            entry[0][0].casefold() in topic.casefold(),
            entry[0][1] == rate
            if "swe-bench" in topic.casefold()
            else ("f1" in entry[0][1] if "rag" in topic.casefold() else False),
            len(entry[1]),
        ),
    )[0]
    return benchmark, metric, list(groups[(benchmark, metric)].values())


def _reconciled_markdown(
    context: dict[str, Any], *, columns: tuple[str, str, str, str]
) -> list[str]:
    evidence = {}
    for item in _rows(context["evidence_registry"]):
        metrics = item["metric_table"]
        benchmark, variant = _canonical_benchmark(metrics["benchmark"])
        split = metrics.get("split", variant or None)
        key = (
            benchmark,
            item["paper_id"],
            metrics["method"].strip(),
            json.dumps(split, ensure_ascii=False, sort_keys=True),
        )
        evidence.setdefault(key, []).append(item)
    lines = []

    def cell(value: Any) -> str:
        return " ".join(str(value).splitlines()).replace("|", r"\|")

    for table in context["reconciled_tables"]:
        benchmark = table["benchmark"]
        entries = table["rows"]
        # A reconciled row can combine measurements from multiple registered chunks.
        lines += [
            "",
            f"### {benchmark}",
            "",
            f"| {' | '.join(columns)} |",
            "| --- | --- | --- | --- |",
        ]
        for row in entries:
            measurements = "; ".join(
                f"{key}: {value}"
                for key, value in row.items()
                if key not in {"benchmark", "paper_id", "method"}
            )
            split = json.dumps(row.get("split"), ensure_ascii=False, sort_keys=True)
            sources = evidence.get((benchmark, row["paper_id"], row["method"], split), [])
            lines.append(
                f"| {cell(row['method'])} | {cell(row['paper_id'])} | {cell(measurements)} | "
                f"{_markers(sources)} |"
            )
    return lines


def _reported(item: dict[str, Any]) -> str:
    return f"{item['claim'].rstrip('.!?')} [{item['index']}]"


def _preferred_rows(rows: list[dict[str, Any]], topic: str) -> list[dict[str, Any]]:
    papers = _focus_papers(topic)
    focused = [row for row in rows if row["paper_id"] in papers]
    return focused or rows


def _quantitative(entries: list[dict[str, Any]], topic: str) -> str:
    rows = _preferred_rows(_rows(entries), topic)
    benchmark, metric, comparison = _comparison(rows, topic)
    if comparison:
        percent = "%" if "%" in metric else ""
        values = "; ".join(
            f"{item['metric_table']['method']} reports {value:g}{percent} [{item['index']}]"
            for item, value in comparison
        )
        qualifier = (
            "In the synthetic example for"
            if any(item["metric_table"].get("provenance") == "Synthetic" for item, _ in comparison)
            else "On"
        )
        metric = metric.removesuffix(" (%)").replace("f1", "F1")
        return f"{qualifier} {benchmark}, the reported {metric} varies by configuration: {values}."
    if rows:
        return f"{_reported(rows[0])}."
    return f"These retrieved passages describe method design qualitatively {_markers(entries[:2])}."


_MECHANISMS = {
    "2405.15793": ("the interface through which the agent navigates the codebase", "the interface"),
    "2407.01489": ("the separation of code localization from repair", "the repair workflow"),
    "2407.16741": ("the execution environment available to the agent", "the agent environment"),
    "2406.10252": (
        "the organization of retrieval around a survey outline",
        "the drafting workflow",
    ),
    "2401.18059": ("the representation of documents before retrieval", "the retrieval index"),
    "2310.11511": ("the interaction of retrieval and generation", "decoding"),
}


def _mechanisms(entries: list[dict[str, Any]], topic: str, *, summary: bool = False) -> str:
    passages = _passages(entries, topic)
    if not passages:
        return (
            f"The available tables document system-level outcomes, leaving the contribution of "
            f"individual components unresolved {_markers(entries[:2])}."
        )
    first = passages[0]
    if len(passages) < 2:
        return (
            f"{_reported(first)}. This passage identifies a design choice whose independent "
            f"contribution would need to be measured in a controlled ablation [{first['index']}]."
        )
    second = passages[-1] if len(passages) > 2 and not summary else passages[1]
    first_scope = _MECHANISMS.get(first["paper_id"])
    second_scope = _MECHANISMS.get(second["paper_id"])
    sources = _markers([first, second])
    if summary and first_scope and second_scope:
        return (
            f"The studies intervene at different stages, changing {first_scope[0]} "
            f"[{first['index']}] or {second_scope[0]} [{second['index']}]. A common evaluation "
            f"would need to hold the other stages fixed before attributing any difference in "
            f"the reported outcomes to those choices {sources}."
        )
    first_stage = first_scope[1] if first_scope else "one part of the system"
    second_stage = second_scope[1] if second_scope else "a different part of the system"
    return (
        f"{_reported(first)}. {_reported(second)}. These choices act on "
        f"{first_stage} and {second_stage}, "
        f"respectively, so a component-level comparison needs separate controls for both {sources}."
    )


def _other_benchmark(
    entries: list[dict[str, Any]], topic: str, *, chinese: bool = False
) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
    rows = _preferred_rows(_rows(entries), topic)
    benchmark, _, comparison = _comparison(rows, topic, chinese=chinese)
    if comparison:
        for row in rows:
            if row["metric_table"]["benchmark"] != benchmark:
                return row, benchmark, comparison[0][0]
    return None


def _cost_pair(
    rows: list[dict[str, Any]], topic: str, *, cost: str, tokens: str, rate: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    rows = _preferred_rows(rows, topic)
    anchor = next(
        (item for item in rows if {cost, tokens, rate} <= item["metric_table"].keys()), None
    )
    if anchor is None:
        return None, None
    benchmark = anchor["metric_table"]["benchmark"]
    peers = [
        item
        for item in rows
        if item is not anchor
        and item["metric_table"]["benchmark"] == benchmark
        and {cost, rate} <= item["metric_table"].keys()
    ]
    return anchor, min(peers, key=lambda item: item["metric_table"][cost], default=None)


def _quality_and_tokens(
    rows: list[dict[str, Any]], topic: str, quality: str, tokens: str
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in _preferred_rows(rows, topic):
        metrics = item["metric_table"]
        if {quality, tokens} <= metrics.keys():
            groups.setdefault(metrics["benchmark"], []).append(item)
    return next((items[:2] for items in groups.values() if len(items) >= 2), [])


def _benchmark_note(entries: list[dict[str, Any]], topic: str) -> str:
    outside = _other_benchmark(entries, topic)
    if outside:
        row, benchmark, peer = outside
        return (
            f"A separate result illustrates the scope of the evidence: {_reported(row)}. "
            f"Pooling it with {benchmark} would conflate different task populations or "
            f"measurement scales {_markers([row, peer])}."
        )
    sources = _markers((_preferred_rows(_rows(entries), topic) or entries)[:2])
    return (
        f"A common evaluation with the same model and measurement protocol would help "
        f"separate model effects from method effects {sources}."
    )


def _efficiency_topic(topic: str) -> bool:
    return bool(re.search(r"\b(?:tokens?|costs?|efficiency)\b|成本|效率|用量", topic, re.I))


def _survey(context: dict[str, Any]) -> str:
    topic, evidence = context["topic"], context["evidence_registry"]
    lines = ["# " + " ".join(topic.splitlines()), "", "## Abstract", ""]
    intro = "## 1. Introduction and Background"
    methods = "## 2. Core Research Directions and Methodologies"
    benchmarks = "## 3. Experimental Benchmarks and Synthesis"
    limitations = "## 4. Limitations and Future Directions"
    if not evidence:
        return "\n\n".join(
            [
                "\n".join(lines).rstrip(),
                "The retrieval returned insufficient citable evidence.",
                intro,
                "The survey considers evidence directly relevant to the research question.",
                methods,
                "There is insufficient evidence to compare methods.",
                benchmarks,
                "No comparable outcomes were retrieved.",
                limitations,
                "Further retrieval is needed to establish what the literature supports.",
            ]
        )
    rows = _rows(evidence)
    anchor = _markers((_preferred_rows(rows, topic) or evidence)[:2])
    lines += [
        f"{_quantitative(evidence, topic)} "
        f"The survey treats these results as properties of the evaluated configurations "
        f"because the studies vary in which methods, models, and outcomes they report {anchor}. "
        + _mechanisms(evidence, topic, summary=True),
        "",
        intro,
        "",
        f"The review organizes the question around methodological design and evaluation "
        f"protocols, using published outcomes within their recorded settings {anchor}.",
        "",
        methods,
    ]
    for section in context["sections"]:
        entries = [item for item in evidence if item["node_id"] == section["node_id"]]
        if not entries:
            continue
        heading = section["sub_topic"].removeprefix(f"{topic} — ")
        heading = "Evidence and methods" if heading == topic else heading.capitalize()
        quantitative = f"{_quantitative(entries, topic)} {_benchmark_note(entries, topic)}"
        mechanisms = _mechanisms(entries, topic)
        first, second = (
            (quantitative, mechanisms)
            if "benchmark" in heading.casefold()
            else (mechanisms, quantitative)
        )
        lines += ["", f"### {heading}", "", first, "", second]

    lines += [
        "",
        benchmarks,
        "",
        f"The reconciliation groups reports by benchmark and preserves original units and "
        f"provenance, since a rate on one split answers a different question from a score or "
        f"citation metric on another benchmark {anchor}."
        if rows
        else f"The retrieved sources provide too little tabular evidence for alignment {anchor}.",
    ]
    lines += _reconciled_markdown(context, columns=("Method", "Paper", "Measurements", "Source"))
    cost, peer = _cost_pair(
        rows, topic, cost="average cost (usd)", tokens="average tokens", rate="resolve rate (%)"
    )
    token_examples = _quality_and_tokens(rows, topic, "citation f1", "input tokens")
    if cost and _efficiency_topic(topic):
        m = cost["metric_table"]
        contrast = ""
        if peer:
            other = peer["metric_table"]
            contrast = (
                f" On the same named split, {other['method']} reports "
                f"{other['resolve rate (%)']:g}% at ${other['average cost (usd)']:.2f} per problem "
                f"[{peer['index']}], so the observed cost–performance difference also reflects "
                f"a change in configuration {_markers([cost, peer])}."
            )
        lines += [
            "",
            f"For {m['method']} on {m['benchmark']}, pairing {m['resolve rate (%)']:g}% "
            f"resolution with {m['average tokens']:,} tokens and an average API cost of "
            f"${m['average cost (usd)']:.2f} makes the resource requirement concrete "
            f"[{cost['index']}].{contrast} Comparing efficiency directly would require "
            f"token counts from each method under the same model and pricing assumptions "
            f"[{cost['index']}].",
        ]
    elif token_examples and _efficiency_topic(topic):
        first, second = token_examples
        a, b = first["metric_table"], second["metric_table"]
        sources = _markers(token_examples)
        lines += [
            "",
            f"The synthetic survey benchmark pairs a citation F1 of {a['citation f1']:g} "
            f"with {a['input tokens']:,} input tokens for the {a['method'].lower()}, versus "
            f"{b['citation f1']:g} and {b['input tokens']:,} input tokens for the "
            f"{b['method'].lower()} {sources}. These illustrative values show how a study "
            f"could report grounding quality and resource use jointly {sources}. A measured "
            "effect would require repeating both methods on a shared, independently annotated "
            f"corpus {sources}.",
        ]
    lines += [
        "",
        limitations,
        "",
        f"Differences in benchmark splits, model backends and measurement definitions limit how "
        f"far these findings transfer to new tasks {anchor}. Matched-model experiments with a "
        f"fixed budget, consistent scoring and explicit uncertainty would help separate design "
        f"effects from the influence of the evaluation protocol {anchor}.",
    ]
    return "\n".join(lines)


@dataclass(frozen=True)
class MockPolicy:
    branches: tuple[str, str]
    focuses: tuple[tuple[str, ...], tuple[str, ...]]
    split_reasoning: str
    search_reasoning: str
    leaf: Callable[[list[dict[str, Any]], int], dict[str, Any]]
    survey: Callable[[dict[str, Any]], str]
    join_summaries: Callable[[list[str]], str]

    def sub_topics(self, topic: str) -> list[str]:
        return [f"{topic} — {branch}" for branch in self.branches]

    def queries(self, branch: str, index: int) -> list[str]:
        return [f"{branch} {focus}" for focus in self.focuses[index]]


_ENGLISH = MockPolicy(
    branches=_BRANCHES,
    focuses=_FOCUSES,
    split_reasoning="Research benchmark measurements and methodological differences.",
    search_reasoning="Retrieve full-text evidence for this question.",
    leaf=_leaf,
    survey=_survey,
    join_summaries=" ".join,
)


def mock_completion(
    messages: Messages, simulate_invalid_action: bool, policy: MockPolicy = _ENGLISH
) -> str | dict[str, Any]:
    system, user = messages[0]["content"], messages[-1]["content"]
    if system.startswith("Survey critic"):
        return {"verdict": "pass", "issues": [], "weak_node_ids": [], "suggested_queries": []}
    if system.startswith("Traceable survey writer") or user.startswith("Traceable survey writer"):
        return policy.survey(json.loads(user.split("\n", 1)[-1]))
    if system.startswith("Bottom-up synthesis"):
        children = json.loads(user)["children"]
        return policy.join_summaries([child["summary_h"] for child in children])
    if system.startswith("HET controller"):
        context = json.loads(user.split(f"\n\n{RETRY_PREFIX}", 1)[0])
        allowed = system.split("Allowed now: ", 1)[1].split(".", 1)[0]
        if context["depth"] == 0 and "SplitSubTopics" in allowed:
            if simulate_invalid_action and f"\n\n{RETRY_PREFIX}" not in user:
                return '{"action_type": "SplitSubTopics"'
            return {
                "action_type": "SplitSubTopics",
                "reasoning": policy.split_reasoning,
                "sub_topics": policy.sub_topics(context["sub_topic"]),
            }
        observations = context["local_observations"]
        branch = context["sub_topic"]
        branch_index = int(branch.endswith(policy.branches[1]))
        if "ToolCall" in allowed and len(observations) < len(policy.focuses[branch_index]):
            query = policy.queries(branch, branch_index)[len(observations)]
            return _tool(query, policy.search_reasoning)
        return policy.leaf(observations, branch_index)
    if system.startswith("Flat research agent"):
        topic = json.loads(messages[1]["content"])["topic"]
        prefix = "MCP observation:\n"
        observations = [
            json.loads(message["content"][len(prefix) :])
            for message in messages[2:]
            if message["role"] == "user" and message["content"].startswith(prefix)
        ]
        groups = [
            policy.queries(branch, index) for index, branch in enumerate(policy.sub_topics(topic))
        ]
        queries = [query for group in groups for query in group]
        if len(observations) < len(queries):
            return _tool(queries[len(observations)], policy.search_reasoning)
        first = policy.leaf(observations[: len(groups[0])], 0)
        second = policy.leaf(observations[len(groups[0]) :], 1)
        first["summary_h"] = policy.join_summaries([first["summary_h"], second["summary_h"]])
        first["extracted_evidence"].extend(second["extracted_evidence"])
        return first
    raise ValueError("No offline mock rule matches this prompt. Supply a scripted callback.")
