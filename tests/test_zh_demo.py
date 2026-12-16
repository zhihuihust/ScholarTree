import json
import re
from pathlib import Path
from shutil import copyfile

import pytest
from streamlit.testing.v1 import AppTest

from app import streamlit_app_zh as zh
from scholartree.agent.traceable_writer import CitationEntry, verify_citations
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import _tokens


def test_chinese_tokenization_and_hybrid_search(tmp_path):
    assert _tokens("在SWE-bench上比较解决率与Token用量") == [
        "在",
        "swe",
        "bench",
        "上比",
        "比较",
        "较解",
        "解决",
        "决率",
        "率与",
        "token",
        "用量",
    ]
    papers = json.loads(zh._CORPUS.read_text(encoding="utf-8"))
    assert [paper["paper_id"] for paper in papers] == [
        paper["paper_id"] for paper in load_sample_papers()
    ]
    retriever = zh._demo_retriever(tmp_path / "index_zh")
    assert retriever.chunk_count == sum(len(chunk_paper(paper)) for paper in papers)
    results = retriever.search("解决率与平均成本", top_k=5)
    assert any(
        hit.paper_id == "2407.01489"
        and hit.chunk_type == "table"
        and "解决率" in hit.content
        and hit.bm25_rank
        and hit.dense_rank
        for hit in results
    )
    results = retriever.search("候选补丁如何通过回归测试验证", top_k=3)
    assert any(
        hit.paper_id == "2407.01489"
        and hit.chunk_type == "text"
        and "回归测试" in hit.content
        and hit.bm25_rank
        and hit.dense_rank
        for hit in results
    )


def test_chinese_citation_coverage_counts_each_sentence():
    citation = CitationEntry(
        index=1,
        evidence_id="ev1",
        paper_id="paper",
        paper_title="样例论文",
        year=None,
        source_chunk_id="chunk",
        source_quote="证据",
        node_id="N0",
        node_path=["N0"],
    )
    draft = (
        "## 摘要\n\n第一句有引用 [1]。第二句没有！问题？[1]第四句有引用. [1] "
        "Fifth sentence [1]! Sixth sentence?\n\n## 参考文献\n[99] 伪造来源"
    )
    report, metrics = verify_citations(draft, [citation])
    assert metrics["substantive_sentence_count"] == 6
    assert metrics["citation_coverage"] == pytest.approx(4 / 6)
    assert metrics["valid_citation_rate"] == 1.0
    assert "[99]" not in report
    assert report.count("## 参考文献") == 1


@pytest.mark.asyncio
async def test_chinese_offline_het_and_flat_ablation(tmp_path, monkeypatch):
    monkeypatch.setattr(zh, "_INDEX", tmp_path / "index_zh")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "bge-m3")
    monkeypatch.setenv("RERANKER_BACKEND", "bge-reranker")

    payload = await zh._research(zh._DEMO_TOPIC, mock=True, compare=True)
    row = payload["results"][0]
    assert row["token_reduction_pct"] > 0
    assert (tmp_path / "index_zh" / "bm25_corpus.json").is_file()
    assert not (tmp_path / "index").exists()
    het, flat = row["het"], row["flat"]
    assert het["metrics"]["total_tokens"] < flat["metrics"]["total_tokens"]
    for report in (het, flat):
        assert report["metrics"]["valid_citation_rate"] == 1.0
        assert report["metrics"]["citation_coverage"] == 1.0
        assert report["metrics"]["total_tool_calls"] == 7
        assert all(
            f"## {heading}" in report["markdown"]
            for heading in ("摘要", "3. 实验基准与综合对比", "4. 局限性与未来研究方向", "参考文献")
        )
        assert re.search(r"\[1\]。", report["markdown"])
        assert len(report["citations"]) == len(het["citations"])
        _, references = report["markdown"].split("## 参考文献\n\n")
        assert len(references.splitlines()) == len(
            {entry["paper_id"] for entry in report["citations"]}
        )
        assert {entry["paper_id"] for entry in report["citations"]} >= {
            "2405.15793",
            "2407.01489",
            "2407.16741",
        }
        lite = next(
            table
            for table in report["reconciled_tables"]["tables"]
            if table["benchmark"] == "swe-bench lite"
        )
        assert all("解决率 (%)" in entry for entry in lite["rows"])

    corpus = json.loads(zh._CORPUS.read_text(encoding="utf-8"))
    chunks = {chunk.chunk_id: chunk for paper in corpus for chunk in chunk_paper(paper)}
    nodes = het["tree"]["nodes"]
    assert nodes["N0"]["status"] == "split"
    assert len(nodes["N0"]["children_ids"]) == 2
    assert all(re.search(r"[\u4e00-\u9fff]", node["summary_h"]) for node in nodes.values())
    for citation in het["citations"]:
        assert citation["source_quote"] in chunks[citation["source_chunk_id"]].content
        assert citation["node_path"] == ["N0", citation["node_id"]]


def test_streamlit_chinese_offline_demo(tmp_path):
    app_file = tmp_path / "app/streamlit_app_zh.py"
    app_file.parent.mkdir()
    (tmp_path / "data").mkdir()
    copyfile(Path(zh.__file__), app_file)
    copyfile(zh._CORPUS, tmp_path / "data/sample_papers_zh.json")
    app = AppTest.from_file(str(app_file), default_timeout=20).run()
    assert not app.exception
    assert app.title[0].value == zh._TITLE
    assert app.button[0].label == "运行中文离线 Demo（含 HET vs Flat 对比）"

    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == [
        "可溯源学术综述与 HET 证据树",
        "消融对比：HET 分层证据树 vs Flat 扁平基线",
    ]
    assert any("## 摘要" in item.value for item in app.markdown)
    assert any(item.value == "引用角标溯源检查器" for item in app.subheader)
    assert any(item.label == "指标冲突检测" for item in app.expander)
    assert any("N0 → N0.1" in item.value for item in app.text)
    assert any("原文切片 ID" in item.value for item in app.text)
    assert any("📍" in item.value for item in app.text)
    assert app.code[0].value
    assert {metric.label for metric in app.metric} == {
        "Token 节省比例",
        "HET 总 Token",
        "Flat 基线总 Token",
        "角标有效率",
    }
    assert app.metric[3].value == "100.0%"
    assert app.table
    assert app.get("vega_lite_chart") or app.get("arrow_vega_lite_chart")

    citation = next(select for select in app.selectbox if select.label == "选择引用角标")
    report = app.session_state["zh_research_result"]["results"][0]["het"]
    target = report["citations"][-1]
    citation.select(target["index"]).run()
    assert not app.exception
    assert app.code[0].value == target["source_quote"]
    assert any(f"📍 {target['node_id']} · 🟢 已确认叶子" in item.value for item in app.text)

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "zh.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    app.run()
    saved = next(select for select in app.selectbox if select.label == "选择研究报告或消融结果")
    saved.select(outputs / "zh.json").run()
    assert not app.exception
    assert any("## 摘要" in item.value for item in app.markdown)
    assert not app.metric
