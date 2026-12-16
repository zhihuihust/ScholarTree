"""Chinese Streamlit app for the ScholarTree offline demo and live research."""

import asyncio
import json
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import streamlit as st

from scholartree.agent._mock_zh import ChineseScriptedMockLLMClient
from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import use_client
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.rag.chunker import chunk_paper
from scholartree.rag.hybrid_retriever import HybridRetriever, local_index_lock

_ROOT = Path(__file__).resolve().parents[1]
_OUTPUTS = _ROOT / "outputs"
_INDEX = _ROOT / "data/index_zh"
_CORPUS = _ROOT / "data/sample_papers_zh.json"
_TITLE = "ScholarTree 中文演示版 · 基于分层证据树的学术深度研究 Agent"
_DEMO_TOPIC = (
    "对比主流大模型代码 Agent（SWE-agent、Agentless、OpenHands）"
    "在 SWE-bench 上的解决率与 Token 成本"
)
_LIVE_INSTRUCTION = (
    "请用中文撰写子主题、摘要和最终学术综述，使用「摘要」「跨论文定量实验对比」"
    "和「局限性与开放挑战」作为标题。保留论文 ID、切片 ID 和引用角标，逐字引用检索到的原文。"
)
_STATUS = {
    "exploring": "🔵 探索中",
    "split": "🟣 已拆解",
    "leaf_confirmed": "🟢 已确认叶子",
    "aborted": "⚪ 已终止",
}


@cache
def _demo_retriever(index_dir: Path) -> HybridRetriever:
    with local_index_lock(index_dir):
        retriever = HybridRetriever(
            index_dir, embedding_backend="tfidf", reranker_backend="lexical"
        )
        if retriever.chunk_count == 0:
            papers = json.loads(_CORPUS.read_text(encoding="utf-8"))
            retriever.index_chunks([chunk for paper in papers for chunk in chunk_paper(paper)])
    return retriever


async def _research(topic: str, *, mock: bool, compare: bool) -> dict[str, Any]:
    topic = topic.strip()
    if not topic:
        raise ValueError("请输入研究主题。")
    if mock:
        bus = MCPToolBus(retriever=await asyncio.to_thread(_demo_retriever, _INDEX))
    else:
        key = Settings().openai_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError("请设置 OPENAI_API_KEY，或运行中文离线 Demo。")
        bus = MCPToolBus()
        topic = f"{topic}\n\n{_LIVE_INSTRUCTION}"
    async with use_client(ChineseScriptedMockLLMClient() if mock else None) as client:
        report = await run_scholartree(topic, llm_client=client, tool_bus=bus, language="zh")
        het = report.model_dump(mode="json")
        if not compare:
            return het
        flat = await run_flat_baseline(topic, llm_client=client, tool_bus=bus, language="zh")
    flat_tokens = flat["metrics"]["total_tokens"]
    het_tokens = het["metrics"]["total_tokens"]
    return {
        "token_accounting": (
            "mock_character_estimate" if mock else "provider_usage_with_estimate_if_missing"
        ),
        "results": [
            {
                "topic": report.topic,
                "het": het,
                "flat": flat,
                "token_reduction_pct": 100 * (flat_tokens - het_tokens) / flat_tokens
                if flat_tokens
                else 0.0,
            }
        ],
    }


def _is_report(payload: Any) -> bool:
    return isinstance(payload, dict) and isinstance(payload.get("markdown"), str)


def _load_result() -> dict[str, Any] | None:
    with st.sidebar:
        st.header("研究控制台")
        topic = st.text_input("研究主题", value=_DEMO_TOPIC)
        compare = st.checkbox("真实 API 运行时同步对比 Flat 扁平基线")
        offline = st.button("运行中文离线 Demo（含 HET vs Flat 对比）", type="primary")
        live = st.button("运行真实 API 中文调研")
        st.header("加载已保存结果")
        paths = sorted(_OUTPUTS.rglob("*.json"))
        path = st.selectbox(
            "选择研究报告或消融结果",
            [None, *paths],
            format_func=lambda item: str(item.relative_to(_OUTPUTS)) if item else "请选择文件",
        )
        upload = st.file_uploader("上传研究报告或消融结果 JSON", type="json")

    if offline or live:
        try:
            with st.spinner("正在检索论文、整理证据并生成综述…"):
                result = asyncio.run(_research(topic, mock=offline, compare=offline or compare))
        except ValueError as error:
            st.error(f"研究运行失败。{error}")
        except Exception as error:
            st.error(f"研究运行失败（{type(error).__name__}）。")
        else:
            st.session_state["zh_research_result"] = result
            return result
    try:
        if upload is not None:
            payload = json.loads(upload.getvalue())
        elif path is not None:
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            return st.session_state.get("zh_research_result")
        if _is_report(payload):
            return payload
        rows = payload.get("results") if isinstance(payload, dict) else None
        if (
            isinstance(rows, list)
            and rows
            and all(
                isinstance(row, dict)
                and _is_report(row.get("het"))
                and _is_report(row.get("flat"))
                and isinstance(row.get("token_reduction_pct"), (int, float))
                for row in rows
            )
        ):
            return payload
        st.error("请选择 ScholarTree 研究报告或消融对比结果。")
    except (ValueError, OSError):
        st.error("无法读取结果文件，请检查 JSON 格式。")
    return None


def _tree_view(tree: dict[str, Any], citation: dict[str, Any] | None, key: str) -> None:
    nodes = tree.get("nodes", {})
    if not nodes:
        st.info("这份报告没有 HET 证据树。")
        return
    path = citation["node_path"] if citation else []
    st.caption("📍 标记当前引用经过的节点")
    for node_id, node in nodes.items():
        status = _STATUS.get(node["status"], node["status"])
        indent = "　" * node["depth"]
        marker = "📍 " if node_id in path else ""
        st.text(f"{indent}{marker}{node_id} · {status} · {node['sub_topic']}")
    node_ids = list(nodes)
    selected = st.selectbox(
        "选择证据节点",
        node_ids,
        index=node_ids.index(path[-1]) if path and path[-1] in nodes else 0,
        key=f"node-{key}-{citation['index'] if citation else 'root'}",
    )
    node = nodes[selected]
    st.caption(f"Token 用量 {node['token_usage']:,} · 工具调用次数 {node['tool_calls_count']}")
    st.write(node["summary_h"] or "此节点暂无摘要。")


def _traceable_survey(report: dict[str, Any]) -> None:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(report["markdown"])
        st.subheader("跨论文对齐实验对比表")
        tables = report.get("reconciled_tables", {})
        for table in tables.get("tables", []):
            st.markdown(f"**{table['benchmark']}**")
            lines = table["markdown_table"].splitlines()
            lines[0] = (
                lines[0].replace("| paper_id |", "| 论文 ID |").replace("| method |", "| 方法 |")
            )
            st.markdown("\n".join(lines))
        if not tables.get("tables"):
            st.caption("当前证据中没有可对齐的实验数据。")
        with st.expander("指标冲突检测"):
            if tables.get("conflicts"):
                for conflict in tables["conflicts"]:
                    st.markdown(
                        f"**{conflict['benchmark']} · {conflict['method']}** · "
                        f"论文 ID `{conflict['paper_id']}`"
                    )
                    st.json(conflict["differences"])
            else:
                st.caption("未检测到同一论文、基准和方法的指标冲突。")

    with right:
        st.subheader("引用角标溯源检查器")
        citations = {entry["index"]: entry for entry in report.get("citations", [])}
        key = sha256(report["markdown"].encode()).hexdigest()[:16]
        citation = None
        if citations:
            selected = st.selectbox(
                "选择引用角标",
                list(citations),
                format_func=lambda index: f"[{index}] {citations[index]['paper_title']}",
                key=f"citation-{key}",
            )
            citation = citations[selected]
            st.caption("根节点 → 子节点")
            st.text(" → ".join(citation["node_path"]))
            st.text(f"论文 ID  {citation['paper_id']}\n原文切片 ID  {citation['source_chunk_id']}")
            st.caption("检索切片原文")
            st.code(citation["source_quote"], language=None)
        else:
            st.caption("这份报告没有带角标的引用。")
        st.subheader("HET 分层证据树浏览器")
        _tree_view(report.get("tree", {}), citation, key)


def _comparison(payload: dict[str, Any], row: dict[str, Any] | None) -> None:
    if row is None:
        st.info("运行中文离线 Demo、开启真实 API 的 Flat 对比，或加载消融结果。")
        return
    if (
        payload.get("aggregate")
        and st.radio("统计范围", ["当前主题", "全部主题平均值"], horizontal=True)
        == "全部主题平均值"
    ):
        flat, het = (payload["aggregate"][mode] for mode in ("flat", "het"))
        reduction = payload["token_reduction_pct"]
    else:
        flat, het = (row[mode]["metrics"] for mode in ("flat", "het"))
        reduction = row["token_reduction_pct"]

    savings, het_total, flat_total, citations = st.columns(4)
    savings.metric("Token 节省比例", f"{reduction:.1f}%")
    het_total.metric("HET 总 Token", f"{het['total_tokens']:,.0f}")
    flat_total.metric("Flat 基线总 Token", f"{flat['total_tokens']:,.0f}")
    citations.metric("角标有效率", f"{het['valid_citation_rate']:.1%}")
    table = {"指标": ["总 Token 消耗", "有效引用率", "句子引用覆盖率", "工具调用次数"]}
    for name, metrics in (("HET 分层证据树", het), ("Flat 扁平基线", flat)):
        table[name] = [
            f"{metrics['total_tokens']:,.0f}",
            f"{metrics['valid_citation_rate']:.1%}",
            f"{metrics['citation_coverage']:.1%}",
            f"{metrics['total_tool_calls']:g}",
        ]
    st.table(table)
    st.bar_chart(
        {
            "方案": ["HET 分层证据树", "Flat 扁平基线"],
            "总 Token 消耗": [het["total_tokens"], flat["total_tokens"]],
        },
        x="方案",
        y="总 Token 消耗",
    )
    if payload.get("token_accounting") == "mock_character_estimate":
        st.caption("离线演示按字符数估算 Token 用量。")


def main() -> None:
    st.set_page_config(page_title=_TITLE, layout="wide")
    st.title(_TITLE)
    payload = _load_result()
    if payload is None:
        st.info("请在研究控制台运行中文离线 Demo，或加载已保存的结果。")
        return
    report, row = payload, None
    if payload.get("results"):
        results = payload["results"]
        index = st.selectbox(
            "选择研究主题", range(len(results)), format_func=lambda i: results[i]["topic"]
        )
        row = results[index]
        report = row["het"]
    survey, comparison = st.tabs(
        ["可溯源学术综述与 HET 证据树", "消融对比：HET 分层证据树 vs Flat 扁平基线"]
    )
    with survey:
        _traceable_survey(report)
    with comparison:
        _comparison(payload, row)


if __name__ == "__main__":
    main()
