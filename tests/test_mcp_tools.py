import asyncio
import io
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import arxiv
import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scholartree.mcp_server import scholar_server
from scholartree.mcp_server.client import MCPToolBus
from scholartree.rag.chunker import DocumentChunk
from scholartree.rag.hybrid_retriever import HybridRetriever

TOOLS = {
    "search_arxiv_metadata",
    "get_citation_graph",
    "hybrid_search_fulltext",
    "reconcile_benchmark_tables",
    "fetch_arxiv_fulltext",
}


@pytest.fixture(autouse=True)
def offline_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "lexical")
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    scholar_server._get_retriever.cache_clear()
    yield
    scholar_server._get_retriever.cache_clear()


def test_search_arxiv_metadata_formats_results_and_handles_partial_failure(monkeypatch):
    paper = SimpleNamespace(
        get_short_id=lambda: "2407.01489v2",
        title="Agentless",
        summary="An academic paper.",
        published=datetime(2024, 7, 1),
        authors=[SimpleNamespace(name="Author One"), SimpleNamespace(name="Author Two")],
        entry_id="https://arxiv.org/abs/2407.01489v2",
    )

    def paged_results(search):
        assert search.query == "ti:Agentless"
        assert search.max_results == 2
        yield paper
        raise arxiv.HTTPError("https://arxiv.org", 0, 503)

    client = Mock()
    client.results.side_effect = paged_results
    client_factory = Mock(return_value=client)
    monkeypatch.setattr(arxiv, "Client", client_factory)
    assert scholar_server.search_arxiv_metadata("  ", 2) == []
    assert scholar_server.search_arxiv_metadata("ti:Agentless", 0) == []
    client_factory.assert_not_called()
    assert scholar_server.search_arxiv_metadata(" ti:Agentless ", 2) == [
        {
            "paper_id": "2407.01489",
            "chunk_id": "2407.01489::abstract",
            "chunk_type": "abstract",
            "source": "arxiv",
            "title": "Agentless",
            "abstract": "An academic paper.",
            "content": "Agentless\n\nAn academic paper.",
            "year": 2024,
            "published_year": 2024,
            "authors": ["Author One", "Author Two"],
            "url": "https://arxiv.org/abs/2407.01489v2",
        }
    ]


def test_citation_graph_limits_edges_and_passes_key(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "offline-test-key")
    url = "https://api.semanticscholar.org/graph/v1/paper/ARXIV:2407.01489"
    paper = {"title": "Example", "year": 2024, "externalIds": {"ArXiv": "2401.00001"}}
    response = httpx.Response(
        200,
        request=httpx.Request("GET", url),
        json={
            "title": "Agentless",
            "year": 2024,
            "citationCount": 20,
            "references": [paper, {"title": "Reference 2"}],
            "citations": [paper, {"title": "Citation 2"}],
        },
    )
    get = Mock(return_value=response)
    monkeypatch.setattr(httpx, "get", get)
    assert scholar_server.get_citation_graph(" arxiv:2407.01489v2 ", limit=1) == {
        "paper_id": "2407.01489",
        "title": "Agentless",
        "year": 2024,
        "citation_count": 20,
        "references": [paper],
        "citations": [paper],
    }
    assert get.call_args.args == (url,)
    assert get.call_args.kwargs["headers"] == {"x-api-key": "offline-test-key"}
    assert "references.externalIds" in get.call_args.kwargs["params"]["fields"]
    assert "citations.externalIds" in get.call_args.kwargs["params"]["fields"]
    assert get.call_args.kwargs["timeout"] == 10.0


@pytest.mark.parametrize(
    ("response_or_error", "error", "status"),
    [
        (httpx.ReadTimeout("timed out"), "timeout", None),
        (httpx.ConnectError("unavailable"), "network_error", None),
        (429, "rate_limited", 429),
        (404, "http_error", 404),
        (200, "invalid_response", None),
    ],
)
def test_citation_graph_failure_fallback(monkeypatch, response_or_error, error, status):
    def get(url, *, headers, **kwargs):
        assert headers == {}
        if isinstance(response_or_error, Exception):
            raise response_or_error
        return httpx.Response(
            response_or_error, content=b"bad JSON", request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    graph = scholar_server.get_citation_graph("2407.01489")
    assert graph["error"] == error
    assert graph.get("status_code") == status
    assert graph["references"] == graph["citations"] == []
    assert graph["citation_count"] is None


def test_hybrid_tool_bootstraps_sample_and_respects_existing_index(tmp_path, monkeypatch):
    result = scholar_server.hybrid_search_fulltext("Agentless SWE-bench Lite token cost", top_k=1)
    assert result[0]["chunk_id"] == "2407.01489::table_1"
    assert (tmp_path / "index/bm25_corpus.json").is_file()
    assert scholar_server.hybrid_search_fulltext("", top_k=1) == []
    assert scholar_server.hybrid_search_fulltext("Agentless", top_k=0) == []

    custom_dir = tmp_path / "custom"
    custom = HybridRetriever(custom_dir)
    custom.index_chunks(
        [
            DocumentChunk(
                chunk_id="custom-1",
                paper_id="custom",
                title="Custom topic",
                section="Methods",
                chunk_type="text",
                content="An entry from a prebuilt index.",
            )
        ]
    )
    monkeypatch.setenv("INDEX_DIR", str(custom_dir))
    results = scholar_server.hybrid_search_fulltext("Custom topic")
    assert [item["chunk_id"] for item in results] == ["custom-1"]
    assert custom.chunk_count == 1


def test_configured_hybrid_tool_applies_cutoff_at_100_chunks(tmp_path):
    index_dir = tmp_path / "index"
    retriever = HybridRetriever(index_dir)
    noise = DocumentChunk(
        chunk_id="noise",
        paper_id="speech",
        title="Speech Recognition",
        section="Methods",
        chunk_type="text",
        content="Acoustic segmentation using recurrent networks.",
    )
    relevant = noise.model_copy(
        update={
            "chunk_id": "relevant",
            "paper_id": "qa",
            "title": "Question Answering",
            "content": "Question answering with document retrieval.",
        }
    )
    noise_chunks = [noise.model_copy(update={"chunk_id": f"noise-{i}"}) for i in range(98)]
    assert retriever.index_chunks([relevant, *noise_chunks]) == 99

    off_topic = "LLM agent memory"
    hits = scholar_server.hybrid_search_fulltext(off_topic, top_k=2)
    assert [hit["rerank_score"] for hit in hits] == [0.0, 0.0]

    retriever.index_chunks([noise])
    assert retriever.chunk_count == 100
    assert scholar_server.hybrid_search_fulltext(off_topic, top_k=2) == []
    hits = scholar_server.hybrid_search_fulltext("question answering", top_k=2)
    assert [hit["chunk_id"] for hit in hits] == ["relevant"]


def test_reconcile_tables_groups_deduplicates_and_preserves_conflicts():
    rows = [
        {
            "paper_id": "p1",
            "metric_table": {
                "benchmark": " SWE-bench  Verified ",
                "method": " B|ase\nline ",
                "score": 32.0,
                "unit": "%",
            },
        },
        {
            "paper_id": "p1",
            "metric_table": {
                "benchmark": "swe-bench verified",
                "method": "B|ase\nline",
                "score": 32,
                "cost_usd": 0.70,
            },
        },
        {
            "paper_id": "p1",
            "metric_table": {
                "benchmark": "SWE-BENCH VERIFIED",
                "method": "B|ase\nline",
                "score": 33.0,
                "cost_usd": 0.80,
            },
        },
        {"paper_id": "p1", "benchmark": "swe-bench verified", "method": "Other", "score": 29},
        {"paper_id": "p2", "benchmark": "swe-bench verified", "method": "Other", "score": 29},
        {"paper_id": "p3", "benchmark": "MMLU", "method": "Baseline", "score": 60},
        {"paper_id": "ignored", "claim": "Unstructured evidence."},
    ]
    reconciled = scholar_server.reconcile_benchmark_tables(rows)
    assert [table["benchmark"] for table in reconciled["tables"]] == ["mmlu", "swe-bench verified"]
    _, table = reconciled["tables"]
    assert table["paper_ids"] == ["p1", "p2"]
    assert len(table["rows"]) == 3
    assert table["rows"][0]["score"] == 32.0
    assert table["rows"][0]["cost_usd"] == 0.70
    assert reconciled["conflicts"] == [
        {
            "benchmark": "swe-bench verified",
            "paper_id": "p1",
            "method": "B|ase\nline",
            "differences": {"score": [32.0, 33.0], "cost_usd": [0.70, 0.80]},
        }
    ]
    lines = table["markdown_table"].splitlines()
    assert len(lines) == 5
    assert lines[0] == "| paper_id | method | cost_usd | score | unit |"
    assert lines[1] == "| --- | --- | --- | --- | --- |"
    assert r"B\|ase line" in lines[2]
    assert scholar_server.reconcile_benchmark_tables([]) == {"tables": [], "conflicts": []}


def test_reconcile_benchmark_variants_preserves_splits_and_split_specific_scores():
    ecg = "CODE (12-lead ECG, held-out test)"
    clinical = "CODE (Clinical Outcomes Study), >2M exams"
    records = [
        {"benchmark": ecg, "score": 91},
        {"benchmark": ecg, "score": 91},
        {"benchmark": ecg, "score": 92},
        {"benchmark": clinical, "score": 87},
        {"benchmark": "CODE; external validation", "split": "External test", "score": 78},
        {"benchmark": "SWE-bench Lite", "score": 42},
        {"benchmark": "SWE-bench Verified", "score": 64},
    ]
    result = scholar_server.reconcile_benchmark_tables(
        [{"paper_id": "p1", "method": "Classifier", **record} for record in records]
    )
    code, lite, verified = result["tables"]
    assert (code["benchmark"], lite["benchmark"], verified["benchmark"]) == (
        "code",
        "swe-bench lite",
        "swe-bench verified",
    )
    assert code["paper_ids"] == ["p1"]
    assert {row["split"]: row["score"] for row in code["rows"]} == {
        ecg: 91,
        clinical: 87,
        "External test": 78,
    }
    assert all("split" not in row for table in (lite, verified) for row in table["rows"])
    assert result["conflicts"] == [
        {
            "benchmark": "code",
            "paper_id": "p1",
            "method": "Classifier",
            "split": ecg,
            "differences": {"score": [91, 92]},
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["in_process", "stdio"])
async def test_mcp_bus_tool_shapes_and_fulltext_round_trip(mode):
    bus = MCPToolBus(mode=mode)
    tools = await bus.list_tools()
    assert {tool["name"] for tool in tools} == TOOLS
    assert all(tool["inputSchema"]["type"] == "object" for tool in tools)
    metadata = next(tool for tool in tools if tool["name"] == "search_arxiv_metadata")
    assert metadata["inputSchema"]["properties"]["max_results"]["default"] == 10
    assert await bus.call_tool("reconcile_benchmark_tables", {"evidence_list": []}) == {
        "tables": [],
        "conflicts": [],
    }
    hits = await bus.call_tool(
        "hybrid_search_fulltext", {"query": "Agentless SWE-bench Lite token cost", "top_k": 1}
    )
    assert isinstance(hits, list) and len(hits) == 1
    assert hits[0]["chunk_id"] == "2407.01489::table_1"
    assert hits[0]["rrf_score"] > 0
    assert await bus.call_tool("fetch_arxiv_fulltext", {"paper_id": "", "top_k": 0}) == []


@pytest.mark.asyncio
async def test_concurrent_stdio_searches_can_share_a_fresh_index():
    args = {"query": "Agentless SWE-bench Lite token cost", "top_k": 1}
    buses = [MCPToolBus(mode="stdio") for _ in range(3)]
    results = await asyncio.gather(
        *(bus.call_tool("hybrid_search_fulltext", args) for bus in buses)
    )
    assert [hits[0]["chunk_id"] for hits in results] == ["2407.01489::table_1"] * len(buses)


@pytest.mark.asyncio
async def test_bus_rejects_unknown_modes_and_in_process_tools():
    with pytest.raises(ValueError, match="mode"):
        MCPToolBus(mode="unsupported")
    with pytest.raises(ValueError, match="Unknown ScholarTree tool"):
        await MCPToolBus().call_tool("unknown", {})


def test_arxiv_html_fulltext_ranks_and_reuses_citable_cache(monkeypatch, tmp_path):
    cache = tmp_path / "arxiv"
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(cache))
    html = """
        <meta name="citation_title" content="Real ECG article">
        <article>
          <nav><p>Navigation text</p></nav>
          <h1>Real ECG article</h1><p>We study wearable signals.</p>
          <h2>Methods</h2><p>Our neural network ingests waveforms.</p>
          <h2>Results</h2><figure>
            <table><thead><tr><th rowspan="2">Model</th><th colspan="2">Metrics</th></tr>
            <tr><th>F1</th><th>Accuracy</th></tr></thead>
            <tr><td>Our model</td><td>0.89</td><td>91%</td></tr></table>
            <figcaption>Table 1. Held-out evaluation</figcaption>
          </figure>
          <figure>
            <span class="ltx_tabular"><span class="ltx_tr">
            <span class="ltx_td">Baseline</span><span class="ltx_td">Score</span></span>
            <span class="ltx_tr"><span class="ltx_td">CNN</span><span class="ltx_td">
            <math><semantics><mn>88</mn><annotation>88</annotation></semantics></math>
            </span></span></span><figcaption>Table 2. Baseline</figcaption>
          </figure>
        </article>
    """
    get = Mock(return_value=httpx.Response(200, text=html))
    monkeypatch.setattr(scholar_server.httpx, "get", get)
    (hit,) = scholar_server.fetch_arxiv_fulltext("arXiv:2610.01234v2", "F1 metrics", 1)
    assert hit["chunk_id"] == "2610.01234::fulltext_table_1"
    assert hit["url"] == "https://arxiv.org/abs/2610.01234"
    assert hit["source"] == "arxiv_fulltext" and hit["title"] == "Real ECG article"
    assert "| Model | Metrics / F1 | Metrics / Accuracy |" in hit["content"]
    assert "| Our model | 0.89 | 91% |" in hit["content"]
    assert "Table 1. Held-out evaluation" in hit["content"]
    assert (cache / "2610.01234.json").is_file()
    cached = scholar_server.fetch_arxiv_fulltext("https://arxiv.org/pdf/2610.01234v3.pdf")
    assert cached[0]["content"] == "We study wearable signals."
    assert any("| CNN | 88 |" in chunk["content"] for chunk in cached)
    get.assert_called_once_with(
        "https://arxiv.org/html/2610.01234", timeout=15.0, follow_redirects=True
    )


def test_arxiv_pdf_fallback_and_graceful_miss(monkeypatch, tmp_path):
    cache = tmp_path / "arxiv"
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(cache))
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for phrase in ("Introduction to waves", "Accuracy on held-out signals was 91 percent"):
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 30 100 Td ({phrase}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    output = io.BytesIO()
    writer.write(output)
    get = Mock(
        side_effect=[
            httpx.Response(200, text="<html><p>Article is unavailable.</p></html>"),
            httpx.Response(200, content=output.getvalue()),
            httpx.ConnectError("offline"),
            httpx.Response(200, content=b"invalid PDF"),
        ]
    )
    monkeypatch.setattr(scholar_server.httpx, "get", get)
    (hit,) = scholar_server.fetch_arxiv_fulltext("2610.01234", "accuracy held-out", 1)
    assert hit["chunk_id"] == "2610.01234::fulltext_p2_c1"
    assert hit["section"] == "Page 2" and "91 percent" in hit["content"]
    assert get.call_args.args[0] == "https://arxiv.org/pdf/2610.01234.pdf"
    assert scholar_server.fetch_arxiv_fulltext("2610.01235")[0]["error"] == "fulltext_unavailable"
    assert not (cache / "2610.01235.json").exists()
    assert scholar_server.fetch_arxiv_fulltext("2610.01236", top_k=0) == []
    assert scholar_server.fetch_arxiv_fulltext("") == []
    assert get.call_count == 4
