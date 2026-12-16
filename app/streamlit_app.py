"""Browse ScholarTree surveys, citation paths, and ablation results."""

import asyncio
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import streamlit as st

from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import ScriptedMockLLMClient, use_client
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.mcp_server.client import MCPToolBus

_OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
_DEMO_TOPIC = "Compare LLM coding agents on SWE-bench Verified and token cost"
_STATUS = {
    "exploring": "🔵 Exploring",
    "split": "🟣 Split",
    "leaf_confirmed": "🟢 Confirmed",
    "aborted": "⚪ Aborted",
}


async def _research(topic: str, mock: bool, compare: bool) -> dict[str, Any]:
    bus = MCPToolBus()
    async with use_client(ScriptedMockLLMClient() if mock else None) as client:
        report = await run_scholartree(topic, llm_client=client, tool_bus=bus)
        het = report.model_dump(mode="json")
        if not compare:
            return het
        flat = await run_flat_baseline(topic, llm_client=client, tool_bus=bus)
        flat_tokens, het_tokens = (result["metrics"]["total_tokens"] for result in (flat, het))
        reduction = 100 * (flat_tokens - het_tokens) / flat_tokens if flat_tokens else 0.0
        return {
            "token_accounting": (
                "mock_character_estimate" if mock else "provider_usage_with_estimate_if_missing"
            ),
            "results": [
                {
                    "topic": report.topic,
                    "het": het,
                    "flat": flat,
                    "token_reduction_pct": reduction,
                }
            ]
        }


def _sources() -> dict[str, Any] | None:
    with st.sidebar:
        st.header("Research")
        topic = st.text_input("Topic", value=_DEMO_TOPIC)
        compare = st.checkbox("Include flat baseline in live run")
        offline = st.button("Offline mock demo", type="primary")
        live = st.button("Run live API")
        st.header("Saved results")
        paths = sorted(_OUTPUTS.rglob("*.json"))
        path = st.selectbox(
            "Report or evaluation",
            [None, *paths],
            format_func=lambda item: (
                "Choose a saved result" if item is None else str(item.relative_to(_OUTPUTS))
            ),
        )
        upload = st.file_uploader("Upload report or evaluation JSON", type="json")
    if offline or live:
        try:
            with st.spinner("Running ScholarTree research…"):
                st.session_state["research_result"] = asyncio.run(
                    _research(topic, mock=offline, compare=offline or compare)
                )
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Research failed ({type(error).__name__}).")
        else:
            return st.session_state["research_result"]
    try:
        if upload is not None:
            payload = json.loads(upload.getvalue())
        elif path is not None:
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            return st.session_state.get("research_result")
        if not isinstance(payload, dict) or not (
            isinstance(payload.get("markdown"), str)
            or (isinstance(payload.get("results"), list) and payload["results"])
        ):
            raise ValueError("Expected a research report or a ScholarTree ablation result.")
        return payload
    except (ValueError, OSError) as error:
        st.error(f"Could not load result. {error}")
        return None


def _tree_view(tree: dict[str, Any], citation: dict[str, Any] | None, key: str) -> None:
    nodes = tree.get("nodes", {})
    if not nodes:
        st.info("This report has no HET tree.")
        return
    path = citation["node_path"] if citation else []
    st.caption("Highlighted nodes belong to the selected citation path.")
    for node_id, node in nodes.items():
        status = _STATUS.get(node["status"], node["status"])
        indent = "\u2003" * node["depth"]
        marker = "📍 " if node_id in path else ""
        st.text(f"{indent}{marker}{node_id} · {status} · {node['sub_topic']}")
    selected = st.selectbox(
        "Inspect a tree node",
        list(nodes),
        index=list(nodes).index(path[-1]) if path and path[-1] in nodes else 0,
        key=f"node-{key}-{citation['index'] if citation else 'root'}",
    )
    node = nodes[selected]
    st.caption(
        f"{node['token_usage']:,} tokens · {node['tool_calls_count']} exploration tool calls"
    )
    st.write(node["summary_h"] or "No summary recorded.")


def _traceable_survey(report: dict[str, Any]) -> None:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(report["markdown"])
        tables = report.get("reconciled_tables", {})
        st.subheader("Reconciled benchmark tables")
        for table in tables.get("tables", []):
            st.markdown(table["markdown_table"])
        if not tables.get("tables"):
            st.caption("No benchmark rows were reconciled.")
        if tables.get("conflicts"):
            with st.expander("Conflicting measurements"):
                st.json(tables["conflicts"])
    with right:
        st.subheader("Citation traceability")
        citations = {entry["index"]: entry for entry in report.get("citations", [])}
        key = sha256(report["markdown"].encode()).hexdigest()[:16]
        citation = None
        if citations:
            selected = st.selectbox(
                "Select a numbered citation",
                list(citations),
                format_func=lambda index: f"[{index}] {citations[index]['paper_title']}",
                key=f"citation-{key}",
            )
            citation = citations[selected]
            st.text(" → ".join(citation["node_path"]))
            st.text(f"Paper ID  {citation['paper_id']}\nChunk ID  {citation['source_chunk_id']}")
            st.code(citation["source_quote"], language=None)
        else:
            st.caption("This report contains no numbered citations.")
        st.subheader("HET tree")
        _tree_view(report.get("tree", {}), citation, key)


def _comparison(payload: dict[str, Any], row: dict[str, Any] | None) -> None:
    if row is None:
        st.info("Run the offline demo, include the flat baseline in a live run, or load eval JSON.")
        return
    options = (
        ["Selected topic", "Benchmark average"] if payload.get("aggregate") else ["Selected topic"]
    )
    scope = st.radio("Metrics for", options, horizontal=True)
    if scope == "Benchmark average":
        flat, het = (payload["aggregate"][mode] for mode in ("flat", "het"))
        reduction = payload["token_reduction_pct"]
    else:
        flat, het = (row[mode]["metrics"] for mode in ("flat", "het"))
        reduction = row["token_reduction_pct"]
    st.metric("Token savings", f"{reduction:.1f}%")
    st.table(
        {
            "Metric": ["Total Tokens", "Valid Citation Rate", "Citation Coverage", "Tool Calls"],
            "Flat": [
                f"{flat['total_tokens']:,.0f}",
                f"{flat['valid_citation_rate']:.1%}",
                f"{flat['citation_coverage']:.1%}",
                f"{flat['total_tool_calls']:g}",
            ],
            "HET": [
                f"{het['total_tokens']:,.0f}",
                f"{het['valid_citation_rate']:.1%}",
                f"{het['citation_coverage']:.1%}",
                f"{het['total_tool_calls']:g}",
            ],
        }
    )
    if payload.get("token_accounting") == "mock_character_estimate":
        st.caption("Offline token counts use a deterministic character estimate.")


def main() -> None:
    st.set_page_config(page_title="ScholarTree", layout="wide")
    st.title("ScholarTree")
    payload = _sources()
    if payload is None:
        st.info("Run research or open a saved result to inspect its evidence.")
        return
    row = None
    report = payload
    if payload.get("results"):
        results = payload["results"]
        index = st.selectbox(
            "Benchmark topic", range(len(results)), format_func=lambda i: results[i]["topic"]
        )
        row = results[index]
        report = row["het"]
    survey, comparison = st.tabs(
        ["Traceable Survey & HET Explorer", "Ablation: HET vs Flat Baseline"]
    )
    with survey:
        _traceable_survey(report)
    with comparison:
        _comparison(payload, row)


if __name__ == "__main__":
    main()
