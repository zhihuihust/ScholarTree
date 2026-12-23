import asyncio
import io
import json
from contextlib import nullcontext
from datetime import datetime
from threading import Event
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
from scholartree.rag.lru_cache import LRUPaperCache
from scholartree.resilience import CircuitBreaker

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
    for name in (
        "SCHOLARTREE_SEARCH_PRIMARY",
        "SCHOLARTREE_ARXIV_BASE_URL",
        "SCHOLARTREE_ARXIV_HTML_TIMEOUT",
        "SCHOLARTREE_ARXIV_PDF_TIMEOUT",
        "SCHOLARTREE_ARXIV_CACHE_DIR",
        "SCHOLARTREE_ARXIV_CACHE_MAX_PAPERS",
        "SCHOLARTREE_ARXIV_CACHE_MAX_MB",
        "SCHOLARTREE_ENABLE_CACHE_SEARCH",
        "HF_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scholar_server, "_FULLTEXT_MISS_UNTIL", {})
    scholar_server.reset_circuit_breakers()
    monkeypatch.setattr(scholar_server, "_LAST_ARXIV_AT", 0.0)
    scholar_server._get_retriever.cache_clear()
    yield
    scholar_server._get_retriever.cache_clear()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"failure_threshold": 0}, {"base_cooldown": 0}, {"max_cooldown": 29},
        {"jitter_ratio": -0.01}, {"jitter_ratio": 1.01},
    ],
)
def test_circuit_breaker_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        CircuitBreaker("test", **kwargs)


def test_circuit_breaker_backoff_single_probe_and_recovery():
    now = 0.0
    breaker = CircuitBreaker("test", clock=lambda: now, rand=lambda: 0.5, max_cooldown=120)
    assert breaker.state == "closed" and breaker.allow_request()
    assert breaker.record_failure() == 0 and breaker.allow_request()
    for delay in (30, 60, 120, 120):
        cooldown = breaker.record_failure()
        assert cooldown == pytest.approx(delay * 1.05)
        assert breaker.state == "open" and not breaker.allow_request()
        now += cooldown
        assert breaker.state == "half_open"
        assert breaker.allow_request() and not breaker.allow_request()
        breaker.release_probe()
        assert breaker.allow_request() and not breaker.allow_request()
    breaker.record_success()
    assert breaker.state == "closed" and breaker.allow_request()
    assert breaker.record_failure() == 0
    assert breaker.record_failure() == pytest.approx(31.5)
    breaker.reset()
    assert breaker.state == "closed" and breaker.allow_request()


def test_metadata_outages_skip_open_providers_and_probe_after_cooldown(monkeypatch):
    now = 0.0
    breaker = CircuitBreaker("openalex", clock=lambda: now, jitter_ratio=0)
    monkeypatch.setattr(scholar_server, "_OPENALEX_BREAKER", breaker)
    monkeypatch.setenv("SCHOLARTREE_SEARCH_PRIMARY", "openalex")
    get = Mock(side_effect=[
        httpx.Response(503), httpx.Response(429), httpx.Response(200, json={"results": []})
    ])
    monkeypatch.setattr(httpx, "get", get)
    arxiv_client = Mock()
    arxiv_client.results.side_effect = OSError("offline")
    monkeypatch.setattr(arxiv, "Client", Mock(return_value=arxiv_client))
    hf = Mock(return_value=[{"paper_id": "fallback"}])
    monkeypatch.setattr(scholar_server, "_huggingface_papers_search", hf)
    for _ in range(3):
        assert scholar_server.search_arxiv_metadata("waves") == hf.return_value
    assert get.call_count == 2 and breaker.state == "open"
    arxiv_client.results.assert_called_once()
    assert scholar_server._ARXIV_BREAKER.state == "open"
    now += 30
    assert scholar_server.search_arxiv_metadata("waves") == hf.return_value
    assert get.call_count == 3 and breaker.state == "closed"


def test_semantic_scholar_shares_breaker_and_recovers_on_missing_paper(monkeypatch):
    now = 0.0
    breaker = CircuitBreaker("semantic_scholar", clock=lambda: now, jitter_ratio=0)
    monkeypatch.setattr(scholar_server, "_S2_BREAKER", breaker)
    request = httpx.Request("GET", "https://example.test")
    get = Mock(side_effect=[
        httpx.Response(429), httpx.ReadTimeout("offline"), httpx.Response(404, request=request)
    ])
    monkeypatch.setattr(httpx, "get", get)
    assert scholar_server._semantic_scholar_search("waves", 1) == []
    assert scholar_server.get_citation_graph("2407.01489")["error"] == "timeout"
    assert scholar_server._semantic_scholar_search("waves", 1) == []
    assert scholar_server.get_citation_graph("2407.01489")["error"] == "circuit_open"
    assert get.call_count == 2
    now += 30
    assert scholar_server.get_citation_graph("2407.01489")["status_code"] == 404
    assert breaker.state == "closed"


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
    weak = noise.model_copy(update={"chunk_id": "weak", "content": "Question classification."})
    noise_chunks = [noise.model_copy(update={"chunk_id": f"noise-{i}"}) for i in range(97)]
    assert retriever.index_chunks([relevant, weak, *noise_chunks]) == 99

    off_topic = "LLM agent memory"
    hits = scholar_server.hybrid_search_fulltext(off_topic, top_k=2)
    assert [hit["rerank_score"] for hit in hits] == [0.0, 0.0]
    hits = scholar_server.hybrid_search_fulltext("question answering", top_k=2)
    assert [hit["chunk_id"] for hit in hits] == ["relevant", "weak"]

    retriever.index_chunks([noise])
    assert retriever.chunk_count == 100
    assert scholar_server.hybrid_search_fulltext(off_topic, top_k=2) == []
    hits = scholar_server.hybrid_search_fulltext("question answering", top_k=2)
    assert [hit["chunk_id"] for hit in hits] == ["relevant"]


def _cached_chunk(paper_id, content="waveform retrieval", **overrides):
    return {
        "paper_id": paper_id,
        "chunk_id": f"{paper_id}::chunk",
        "title": "Cached paper",
        "section": "Results",
        "chunk_type": "text",
        "content": content,
        **overrides,
    }


def test_lru_cache_recency_and_search_refresh(tmp_path, monkeypatch):
    clock = Mock(side_effect=range(1, 10))
    monkeypatch.setattr("scholartree.rag.lru_cache.time", SimpleNamespace(time=clock))
    directory = tmp_path / "cache"
    cache = LRUPaperCache(directory, max_papers=2)
    assert cache.stats() == {"papers": 0, "bytes": 0}
    assert cache.get("a") is None
    assert cache.search("waveform") == []
    assert not directory.exists()

    a = [_cached_chunk("a")]
    assert cache.put("a", a) == []
    cache.put("b", [_cached_chunk("b", "unrelated")])
    assert cache.get("a") == a
    assert cache.put("c", [_cached_chunk("c", "unrelated")]) == ["b"]
    assert not (directory / "b.json").exists()

    (hit,) = cache.search("waveform retrieval", adaptive=True)
    assert (hit["paper_id"], hit["source"], hit["rerank_score"]) == ("a", "arxiv_cache", 1.0)
    assert hit["bm25_rank"] is hit["dense_rank"] is None
    assert cache.put("d", [_cached_chunk("d")]) == ["c"]
    assert cache.stats() == {
        "papers": 2,
        "bytes": sum((directory / f"{key}.json").stat().st_size for key in ("a", "d")),
    }


def test_lru_cache_byte_limit_and_oversized_paper(tmp_path):
    cache = LRUPaperCache(tmp_path)
    cache.put("a", [_cached_chunk("a")])
    size = cache.stats()["bytes"]
    bounded = LRUPaperCache(tmp_path, max_bytes=size * 2)
    bounded.put("b", [_cached_chunk("b")])
    assert bounded.put("c", [_cached_chunk("c")]) == ["a"]
    assert not (tmp_path / "a.json").exists()
    assert bounded.stats() == {"papers": 2, "bytes": size * 2}
    assert set(bounded.put("d", [_cached_chunk("d", "large" * size)])) == {"b", "c"}
    assert bounded.stats()["papers"] == 1
    assert bounded.stats()["bytes"] > bounded.max_bytes
    assert sorted(path.name for path in tmp_path.glob("[!.]*.json")) == ["d.json"]


def test_lru_cache_adaptive_search_and_environment_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_MAX_PAPERS", "2")
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_MAX_MB", "0.5")
    cache = LRUPaperCache.from_env()
    assert (cache.max_papers, cache.max_bytes) == (2, 512 * 1024)
    cache.put("a", [_cached_chunk("a", "waveform retrieval")])
    cache.put("b", [_cached_chunk("b", "retrieval")])
    fixed = cache.search("waveform retrieval")
    assert [hit["rerank_score"] for hit in fixed] == [1.0, 0.5]
    assert cache.search("waveform retrieval", adaptive=True) == fixed[:1]

    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_MAX_PAPERS", "-2")
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_MAX_MB", "nan")
    defaults = LRUPaperCache.from_env()
    assert (defaults.max_papers, defaults.max_bytes) == (300, 200 * 1024 * 1024)


def test_lru_cache_adopts_legacy_files_and_drops_stale_entries(tmp_path):
    legacy = [_cached_chunk("hep-th/9901001")]
    path = tmp_path / "hep-th_9901001.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    cache = LRUPaperCache(tmp_path)
    assert cache.stats() == {"papers": 1, "bytes": path.stat().st_size}
    assert cache.get("hep-th/9901001") == legacy
    manifest = tmp_path / ".lru_index.json"
    assert json.loads(manifest.read_text())["entries"]["hep-th/9901001"]["filename"] == path.name
    path.unlink()
    assert cache.stats() == {"papers": 0, "bytes": 0}
    assert json.loads(manifest.read_text()) == {"entries": {}}
    path.write_text("invalid json", encoding="utf-8")
    assert cache.get("hep-th/9901001") is None
    assert cache.search("waveform") == []
    bounded = LRUPaperCache(tmp_path, max_papers=1)
    assert bounded.put("hep-th/9901001", legacy) == []
    assert bounded.stats()["papers"] == 1
    assert bounded.get("hep-th/9901001") == legacy


def test_hybrid_tool_merges_cache_and_preserves_static_duplicate(tmp_path, monkeypatch):
    cache = LRUPaperCache.from_env()
    static_chunk = DocumentChunk(**_cached_chunk("static", "waveform retrieval"))
    retriever = HybridRetriever(tmp_path / "index")
    retriever.index_chunks([static_chunk])
    cache.put("static", [_cached_chunk("static", "waveform retrieval cached duplicate")])
    cache.put("hot", [_cached_chunk("hot", "waveform retrieval")])
    hits = scholar_server.hybrid_search_fulltext("waveform retrieval", top_k=2)
    assert [hit["paper_id"] for hit in hits] == ["hot", "static"]
    assert hits[0]["source"] == "arxiv_cache"
    assert hits[1]["content"] == static_chunk.content
    assert hits[1]["rrf_score"] > 0
    assert len(scholar_server.search_local_index(retriever, "waveform retrieval", top_k=2)) == 1
    monkeypatch.setenv("SCHOLARTREE_ENABLE_CACHE_SEARCH", "0")
    assert scholar_server.hybrid_search_fulltext("waveform retrieval", top_k=2) == [hits[1]]


def test_arxiv_fulltext_zero_overlap_surfaces_tables_and_bookends(monkeypatch):
    sections = [
        ("Abstract", "text"),
        ("Methods", "text"),
        ("Results", "text"),
        ("Table 1", "table"),
        ("Table 2", "table"),
        ("Table 3", "table"),
        ("Conclusion", "text"),
    ]
    download = Mock(return_value=[
        {
            "chunk_suffix": str(index),
            "title": "Paper",
            "section": section,
            "chunk_type": kind,
            "content": "Paper content",
        }
        for index, (section, kind) in enumerate(sections)
    ])
    monkeypatch.setattr(scholar_server, "_download_fulltext", download)
    hits = scholar_server.fetch_arxiv_fulltext("2610.01234", "xyzzy", top_k=5)
    assert [hit["section"] for hit in hits] == [
        "Table 1", "Table 2", "Abstract", "Conclusion", "Methods"
    ]
    cached = scholar_server.fetch_arxiv_fulltext("2610.01234", "xyzzy", top_k=5)
    assert cached == hits
    download.assert_called_once_with("2610.01234")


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


@pytest.mark.parametrize(
    ("mirror", "base", "timeout"),
    [
        (None, "https://arxiv.org", 12.0),
        (" https://mirror.example/arxiv/ ", "https://mirror.example/arxiv", 2.5),
    ],
)
def test_arxiv_html_fulltext_ranks_and_reuses_citable_cache(
    monkeypatch, tmp_path, mirror, base, timeout
):
    cache = tmp_path / "arxiv"
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(cache))
    if mirror:
        monkeypatch.setenv("SCHOLARTREE_ARXIV_BASE_URL", mirror)
        monkeypatch.setenv("SCHOLARTREE_ARXIV_HTML_TIMEOUT", str(timeout))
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
    stream = Mock(return_value=nullcontext(httpx.Response(200, text=html)))
    monkeypatch.setattr(scholar_server.httpx, "stream", stream)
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
    stream.assert_called_once_with(
        "GET",
        f"{base}/html/2610.01234",
        timeout=httpx.Timeout(min(8.0, timeout), connect=min(6.0, timeout)),
        follow_redirects=True,
        headers={"User-Agent": "ScholarTree/1.0"},
    )


def _pdf_with_text(*phrases):
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for phrase in phrases:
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
    return output.getvalue()


def test_arxiv_pdf_fallback_and_graceful_miss(monkeypatch, tmp_path):
    cache = tmp_path / "arxiv"
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(cache))
    pdf = _pdf_with_text("Introduction to waves", "Accuracy on held-out signals was 91 percent")
    stream = Mock(
        side_effect=[
            nullcontext(httpx.Response(200, text="<html><p>Article is unavailable.</p></html>")),
            nullcontext(httpx.Response(200, content=pdf)),
            httpx.ConnectError("offline"),
            nullcontext(httpx.Response(200, content=b"invalid PDF")),
        ]
    )
    monkeypatch.setattr(scholar_server.httpx, "stream", stream)
    monkeypatch.setattr(scholar_server, "_openalex_oa_pdf_url", lambda _: None)
    (hit,) = scholar_server.fetch_arxiv_fulltext("2610.01234", "accuracy held-out", 1)
    assert hit["chunk_id"] == "2610.01234::fulltext_p2_c1"
    assert hit["section"] == "Page 2" and "91 percent" in hit["content"]
    assert stream.call_args.args == ("GET", "https://arxiv.org/pdf/2610.01234.pdf")
    assert scholar_server.fetch_arxiv_fulltext("2610.01235")[0]["error"] == "fulltext_unavailable"
    assert not (cache / "2610.01235.json").exists()
    assert scholar_server.fetch_arxiv_fulltext("2610.01236", top_k=0) == []
    assert scholar_server.fetch_arxiv_fulltext("") == []
    assert stream.call_count == 4


def test_bounded_fetch_returns_while_stream_is_blocked(monkeypatch, caplog):
    release = Event()
    entered = Event()
    closed = Event()

    def chunks():
        entered.set()
        # A safety timeout keeps an implementation regression from hanging the test.
        release.wait(2)
        yield b"late bytes"

    response = SimpleNamespace(status_code=200, headers={}, iter_bytes=chunks)

    class Stream(nullcontext):
        def __exit__(self, *args):
            closed.set()

    monkeypatch.setattr(httpx, "stream", Mock(return_value=Stream(response)))
    try:
        assert scholar_server._fetch_bounded(
            "https://example.org/slow", total_timeout=0.1, max_bytes=100
        ) is None
        assert entered.is_set()
        assert not closed.is_set()
        assert "Download exceeded 0.1s wall-clock limit" in caplog.text
    finally:
        release.set()
        assert closed.wait(2)


@pytest.mark.parametrize("headers", [{}, {"Content-Length": "invalid"}, {"Content-Length": "5"}])
def test_bounded_fetch_aborts_on_byte_limit(monkeypatch, headers):
    def chunks():
        yield b"123"
        yield b"45"
        pytest.fail("read continued beyond byte cap")

    read = Mock(side_effect=chunks)
    response = SimpleNamespace(status_code=200, headers=headers, iter_bytes=read)
    monkeypatch.setattr(httpx, "stream", Mock(return_value=nullcontext(response)))
    assert scholar_server._fetch_bounded(
        "https://example.org/large", total_timeout=2.0, max_bytes=4
    ) is None
    assert read.call_count == (0 if headers.get("Content-Length") == "5" else 1)


@pytest.mark.parametrize("raw", [None, "", "-1", "0", "invalid", "nan", "inf"])
def test_arxiv_timeout_defaults_to_finite_positive_value(monkeypatch, raw):
    if raw is not None:
        monkeypatch.setenv("SCHOLARTREE_ARXIV_HTML_TIMEOUT", raw)
    assert scholar_server._env_float("SCHOLARTREE_ARXIV_HTML_TIMEOUT", 12.0) == 12.0


def test_arxiv_fulltext_miss_skips_duplicate_and_expires(monkeypatch):
    chunk = {
        "chunk_suffix": "1",
        "chunk_type": "text",
        "section": "Intro",
        "title": "Recovered paper",
        "content": "Recovered text",
    }
    download = Mock(side_effect=[[], [chunk]])
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(scholar_server, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(scholar_server, "_download_fulltext", download)
    paper_id = "2610.01235"
    miss = scholar_server.fetch_arxiv_fulltext(paper_id)
    assert miss[0]["error"] == "fulltext_unavailable"
    assert scholar_server._FULLTEXT_MISS_UNTIL[paper_id] == 400.0
    assert scholar_server.fetch_arxiv_fulltext(f"arXiv:{paper_id}v2") == miss
    download.assert_called_once_with(paper_id)
    clock.return_value = 400.0
    assert scholar_server.fetch_arxiv_fulltext(paper_id)[0]["content"] == "Recovered text"
    assert download.call_count == 2
    assert paper_id not in scholar_server._FULLTEXT_MISS_UNTIL


def test_openalex_primary_search_maps_abstracts_and_ids(monkeypatch):
    url = "https://api.openalex.org/works"
    work = {
        "id": "https://openalex.org/W12345",
        "doi": "https://doi.org/10.48550/ArXiv.2610.01234v2",
        "title": " Research ",
        "publication_year": 2026,
        "abstract_inverted_index": {"waves.": [2], "We": [0], "study": [1]},
        "authorships": [{"author": {"display_name": "Author One"}}, {"author": None}],
    }
    entries = [
        dict(work, abstract_inverted_index={"invalid": [None]}),
        work,
        dict(work, doi=None, locations=[{"pdf_url": "https://arxiv.org/pdf/2610.01235v3.pdf"}]),
        dict(work, doi="https://doi.org/10.1000/example"),
        dict(work, doi=None),
    ]
    response = httpx.Response(200, request=httpx.Request("GET", url), json={"results": entries})
    get = Mock(return_value=response)
    arxiv_client = Mock()
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(arxiv, "Client", arxiv_client)
    monkeypatch.setenv("SCHOLARTREE_SEARCH_PRIMARY", " OpenAlex ")
    results = scholar_server.search_arxiv_metadata(" waves ", 4)
    arxiv_client.assert_not_called()
    assert get.call_args.args == (url,)
    assert get.call_args.kwargs["params"]["search"] == "waves"
    assert get.call_args.kwargs["params"]["per-page"] == 10
    assert get.call_args.kwargs["timeout"] == 8.0
    assert results[0] == {
        "paper_id": "2610.01234",
        "chunk_id": "2610.01234::abstract",
        "chunk_type": "abstract",
        "source": "arxiv",
        "title": "Research",
        "abstract": "We study waves.",
        "content": "Research\n\nWe study waves.",
        "year": 2026,
        "published_year": 2026,
        "authors": ["Author One"],
        "url": "https://arxiv.org/abs/2610.01234",
    }
    assert [hit["paper_id"] for hit in results[1:]] == ["2610.01235", "10.1000/example", "W12345"]
    assert results[2]["source"] == "openalex"
    assert results[3]["url"] == "https://openalex.org/W12345"
    assert len(scholar_server._openalex_search("waves", 1)) == 1


@pytest.mark.parametrize("primary", ["arxiv", "openalex"])
def test_metadata_fallback_order(monkeypatch, primary):
    monkeypatch.setenv("SCHOLARTREE_SEARCH_PRIMARY", primary)
    calls = Mock()
    calls.arxiv.return_value = iter(())
    calls.openalex.return_value = []
    calls.huggingface.return_value = []
    calls.semantic.return_value = []
    calls.europe.return_value = [{"paper_id": "last"}]
    monkeypatch.setattr(arxiv, "Client", Mock(return_value=SimpleNamespace(results=calls.arxiv)))
    for name, provider in (
        ("_openalex_search", calls.openalex),
        ("_huggingface_papers_search", calls.huggingface),
        ("_semantic_scholar_search", calls.semantic),
        ("_europe_pmc_search", calls.europe),
    ):
        monkeypatch.setattr(scholar_server, name, provider)
    assert scholar_server.search_arxiv_metadata("waves") == [{"paper_id": "last"}]
    expected = ["arxiv", "openalex"] if primary == "arxiv" else ["openalex", "arxiv"]
    expected += ["huggingface", "semantic", "europe"]
    assert [entry[0] for entry in calls.mock_calls] == expected


def test_huggingface_prioritizes_configured_endpoint_without_retrying_it(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", " https://hf-mirror.com/ ")
    get = Mock(side_effect=httpx.ConnectTimeout("offline"))
    monkeypatch.setattr(httpx, "get", get)
    assert scholar_server._huggingface_papers_search("waves", 2) == []
    assert [call.args[0] for call in get.call_args_list] == [
        "https://hf-mirror.com/api/papers/search",
        "https://huggingface.co/api/papers/search",
    ]
    assert all(
        call.kwargs["timeout"] == httpx.Timeout(6.0, connect=3.5) for call in get.call_args_list
    )


def test_openalex_oa_pdf_fallback_parses_non_arxiv_fulltext(monkeypatch):
    paper_id = "2610.01234"
    work_url = f"https://api.openalex.org/works/https://doi.org/10.48550/arXiv.{paper_id}"
    pdf_url = "https://repository.example/download/123"
    get = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("GET", work_url),
            json={
                "open_access": {"oa_url": "https://other.example/article.pdf"},
                "locations": [
                    {"pdf_url": f"https://export.arxiv.org/pdf/{paper_id}"},
                    {"pdf_url": pdf_url},
                ],
            },
        )
    )
    pdf = _pdf_with_text("Evidence from the repository.")
    stream = Mock(
        side_effect=[
            nullcontext(httpx.Response(404)),
            nullcontext(httpx.Response(404)),
            nullcontext(httpx.Response(200, content=pdf)),
        ]
    )
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "stream", stream)
    (hit,) = scholar_server.fetch_arxiv_fulltext(paper_id, top_k=1)
    assert hit["content"] == "Evidence from the repository."
    assert hit["url"] == f"https://arxiv.org/abs/{paper_id}"
    get.assert_called_once_with(
        work_url,
        params={"select": "open_access,locations"},
        headers={"User-Agent": "ScholarTree/1.0 (mailto:research@scholartree.local)"},
        timeout=5.0,
    )
    assert [call.args[1] for call in stream.call_args_list] == [
        f"https://arxiv.org/html/{paper_id}",
        f"https://arxiv.org/pdf/{paper_id}.pdf",
        pdf_url,
    ]
