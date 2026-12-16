"""FastMCP tools for academic metadata, evidence retrieval, and reconciliation."""

import asyncio
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from functools import cache, wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import quote

import arxiv
import httpx
import pandas as pd
from mcp.server.fastmcp import FastMCP

from scholartree.config import EmbeddingBackend, RerankerBackend, Settings
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import HybridRetriever, _tokens, local_index_lock

from .arxiv_fulltext import html_chunks, pdf_chunks

mcp = FastMCP("scholartree-scholar")
logger = logging.getLogger(__name__)
_GRAPH_URL = "https://api.semanticscholar.org/graph/v1/paper/ARXIV:"
_GRAPH_FIELDS = (
    "title,year,citationCount,references.paperId,references.title,references.year,"
    "references.externalIds,citations.paperId,citations.title,citations.year,citations.externalIds"
)
_ROW_KEYS = ("benchmark", "paper_id", "method")
_MIN_CHUNKS_FOR_RELEVANCE_CUTOFF = 100
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})", re.I)
_TABLE_TERMS = frozenset(
    (
        "accuracy benchmark comparison f1 metric metrics precision recall "
        "result results score table tables"
    ).split()
)
_TABLE_TERMS_ZH = ("指标", "结果", "基准", "表格", "准确率", "对比")
_EVIDENCE_FIELDS = {
    "claim",
    "evidence_id",
    "metric_table",
    "paper_title",
    "source_chunk_id",
    "source_quote",
    "year",
}


def _arxiv_id(paper_id: str) -> str:
    value = re.sub(
        r"^(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|html|pdf)/)",
        "",
        paper_id.strip(),
        flags=re.I,
    ).removesuffix(".pdf")
    return re.sub(r"v\d+$", "", value, flags=re.I)


def _download_fulltext(paper_id: str) -> list[dict[str, Any]]:
    for endpoint, timeout, parse in (
        (f"html/{paper_id}", 15.0, lambda response: html_chunks(response.text)),
        (f"pdf/{paper_id}.pdf", 20.0, lambda response: pdf_chunks(response.content)),
    ):
        try:
            response = httpx.get(
                f"https://arxiv.org/{endpoint}", timeout=timeout, follow_redirects=True
            )
            if response.status_code == 200 and (chunks := parse(response)):
                return chunks
        except Exception as exc:
            # An invalid upstream response (including a broken PDF) is a retrieval miss.
            logger.warning(
                "arXiv %s full text could not be read (%s)", endpoint, type(exc).__name__
            )
    return []


def _cache_fulltext(path: Path, chunks: list[dict[str, Any]]) -> None:
    temp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
            temp_path = Path(out.name)
            json.dump(chunks, out, ensure_ascii=False)
        temp_path.replace(path)
    except OSError:
        logger.warning("Could not write the arXiv full-text cache")
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                logger.warning("Could not remove temporary arXiv cache file")


def fetch_arxiv_fulltext(paper_id: str, query: str = "", top_k: int = 5) -> list[dict[str, Any]]:
    """Fetch ranked sections or tables from an arXiv article, with per-page PDF fallback."""
    paper_id = _arxiv_id(paper_id).casefold()
    if not paper_id or top_k <= 0:
        return []
    url = f"https://arxiv.org/abs/{paper_id}"
    unavailable = [{"paper_id": paper_id, "error": "fulltext_unavailable", "url": url}]
    if not _ARXIV_ID.fullmatch(paper_id):
        return unavailable
    path = Path(os.getenv("SCHOLARTREE_ARXIV_CACHE_DIR", "data/arxiv_cache"))
    path /= f"{paper_id.replace('/', '_')}.json"
    try:
        chunks = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(chunks, list) or not all(
            isinstance(chunk, dict)
            and chunk.get("paper_id") == paper_id
            and all(
                isinstance(chunk.get(key), str)
                for key in ("chunk_id", "section", "chunk_type", "content")
            )
            for chunk in chunks
        ):
            chunks = []
    except (OSError, ValueError):
        chunks = []
    if not chunks:
        chunks = _download_fulltext(paper_id)
        if not chunks:
            return unavailable
        for chunk in chunks:
            chunk.update(
                chunk_id=f"{paper_id}::fulltext_{chunk.pop('chunk_suffix')}",
                paper_id=paper_id,
                title=chunk["title"] or f"arXiv:{paper_id}",
                source="arxiv_fulltext",
                url=url,
            )
        _cache_fulltext(path, chunks)
    terms = set(_tokens(query))
    if terms:
        table_query = bool(terms & _TABLE_TERMS) or any(term in query for term in _TABLE_TERMS_ZH)

        def score(chunk: dict[str, Any]) -> float:
            headings = set(_tokens(chunk["section"]))
            body = set(_tokens(chunk["content"]))
            overlap = len(terms & body) + 0.5 * len(terms & headings)
            return overlap + (1.5 if table_query and chunk["chunk_type"] == "table" else 0)

        chunks.sort(key=score, reverse=True)
    return chunks[:top_k]


def _semantic_scholar_search(query: str, max_results: int) -> list[dict[str, Any]]:
    key = Settings().semantic_scholar_api_key
    api_key = key.get_secret_value() if key else ""
    headers = {"x-api-key": api_key} if api_key else {}
    try:
        response = httpx.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": query,
                "limit": min(max(max_results, 1), 20),
                "fields": "title,abstract,year,authors,externalIds,url",
            },
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return []
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return []
    results = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        abstract = (item.get("abstract") or "").strip()
        if not title or not abstract:
            continue
        ext = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
        arxiv_raw = ext.get("ArXiv") if isinstance(ext.get("ArXiv"), str) else ""
        paper_id = _arxiv_id(arxiv_raw) if arxiv_raw else str(item.get("paperId") or "").strip()
        if not paper_id:
            continue
        authors = [
            a["name"]
            for a in (item.get("authors") or [])
            if isinstance(a, dict) and isinstance(a.get("name"), str)
        ]
        year = item.get("year") if isinstance(item.get("year"), int) else None
        results.append(
            {
                "paper_id": paper_id,
                "chunk_id": f"{paper_id}::abstract",
                "chunk_type": "abstract",
                "source": "arxiv" if arxiv_raw else "semantic_scholar",
                "title": title,
                "abstract": abstract,
                "content": f"{title}\n\n{abstract}",
                "year": year,
                "published_year": year,
                "authors": authors,
                "url": (
                    f"https://arxiv.org/abs/{paper_id}" if arxiv_raw else (item.get("url") or "")
                ),
            }
        )
        if len(results) >= max_results:
            break
    return results


def _europe_pmc_search(query: str, max_results: int) -> list[dict[str, Any]]:
    try:
        response = httpx.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": min(max(max_results, 1), 20),
            },
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return []
    entries = (
        payload.get("resultList", {}).get("result")
        if isinstance(payload, dict) and isinstance(payload.get("resultList"), dict)
        else None
    )
    if not isinstance(entries, list):
        return []
    results = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        abstract = re.sub(r"<[^>]+>", " ", (item.get("abstractText") or "")).strip()
        abstract = " ".join(abstract.split())
        if not title or not abstract:
            continue
        paper_id = str(item.get("doi") or item.get("pmid") or item.get("id") or "").strip()
        if not paper_id:
            continue
        year_raw = item.get("pubYear")
        year = int(year_raw) if isinstance(year_raw, str) and year_raw.isdigit() else None
        author_str = item.get("authorString") or ""
        authors = [a.strip() for a in author_str.split(",") if a.strip()]
        url = (
            f"https://doi.org/{item['doi']}"
            if item.get("doi")
            else f"https://europepmc.org/article/{item.get('source', 'MED')}/{item.get('id', '')}"
        )
        results.append(
            {
                "paper_id": paper_id,
                "chunk_id": f"{paper_id}::abstract",
                "chunk_type": "abstract",
                "source": "europe_pmc",
                "title": title,
                "abstract": abstract,
                "content": f"{title}\n\n{abstract}",
                "year": year,
                "published_year": year,
                "authors": authors,
                "url": url,
            }
        )
        if len(results) >= max_results:
            break
    return results


_ARXIV_LOCK = threading.Lock()
_LAST_ARXIV_AT = 0.0
_ARXIV_CIRCUIT_OPEN_UNTIL = 0.0
_ARXIV_COOLDOWN_SECONDS = 300.0


def _huggingface_papers_search(query: str, max_results: int) -> list[dict[str, Any]]:
    payload = None
    for base in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            response = httpx.get(
                f"{base}/api/papers/search",
                params={"q": query},
                headers={"User-Agent": "ScholarTree/1.0"},
                timeout=8.0,
                follow_redirects=True,
            )
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and data:
                payload = data
                break
        except (httpx.HTTPError, ValueError):
            continue
    if not isinstance(payload, list):
        return []
    results = []
    for item in payload:
        paper = item.get("paper") if isinstance(item, dict) else None
        if not isinstance(paper, dict):
            continue
        paper_id = _arxiv_id(str(paper.get("id") or ""))
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("summary") or "").strip()
        if not paper_id or not title or not abstract:
            continue
        published = str(paper.get("publishedAt") or "")
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            a["name"]
            for a in (paper.get("authors") or [])
            if isinstance(a, dict) and isinstance(a.get("name"), str)
        ]
        results.append(
            {
                "paper_id": paper_id,
                "chunk_id": f"{paper_id}::abstract",
                "chunk_type": "abstract",
                "source": "arxiv",
                "title": title,
                "abstract": abstract,
                "content": f"{title}\n\n{abstract}",
                "year": year,
                "published_year": year,
                "authors": authors,
                "url": f"https://arxiv.org/abs/{paper_id}",
            }
        )
        if len(results) >= max_results:
            break
    return results


def _bound_arxiv_timeout(client: Any, timeout: float = 10.0) -> None:
    session = getattr(client, "_session", None)
    original = getattr(session, "request", None)
    if callable(original) and type(session).__module__.startswith("requests"):
        session.headers.update({"User-Agent": "ScholarTree/1.0"})
        session.request = lambda *args, **kwargs: original(*args, **{**kwargs, "timeout": timeout})


def search_arxiv_metadata(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search arXiv for papers by title, abstract, authors, or keywords."""
    if not query.strip() or max_results <= 0:
        return []
    global _LAST_ARXIV_AT, _ARXIV_CIRCUIT_OPEN_UNTIL
    results = []
    if time.monotonic() >= _ARXIV_CIRCUIT_OPEN_UNTIL:
        try:
            client = arxiv.Client(
                page_size=min(max(max_results, 1), 25),
                delay_seconds=1.5,
                num_retries=0,
            )
            _bound_arxiv_timeout(client, timeout=6.0)
            search = arxiv.Search(query=query.strip(), max_results=max_results)
            with _ARXIV_LOCK:
                wait = 1.5 - (time.monotonic() - _LAST_ARXIV_AT)
                if wait > 0:
                    time.sleep(wait)
                try:
                    for result in client.results(search):
                        paper_id = _arxiv_id(result.get_short_id())
                        results.append(
                            {
                                "paper_id": paper_id,
                                "chunk_id": f"{paper_id}::abstract",
                                "chunk_type": "abstract",
                                "source": "arxiv",
                                "title": result.title,
                                "abstract": result.summary,
                                "content": f"{result.title}\n\n{result.summary}",
                                "year": result.published.year,
                                "published_year": result.published.year,
                                "authors": [author.name for author in result.authors],
                                "url": result.entry_id,
                            }
                        )
                finally:
                    _LAST_ARXIV_AT = time.monotonic()
        except (arxiv.HTTPError, arxiv.UnexpectedEmptyPageError, OSError) as exc:
            logger.warning("arXiv metadata request ended early (%s)", type(exc).__name__)
            if not results:
                _ARXIV_CIRCUIT_OPEN_UNTIL = time.monotonic() + _ARXIV_COOLDOWN_SECONDS
    if not results:
        results = _huggingface_papers_search(query.strip(), max_results)
    if not results:
        results = _semantic_scholar_search(query.strip(), max_results)
    if not results:
        results = _europe_pmc_search(query.strip(), max_results)
    return results


def get_citation_graph(paper_id: str, limit: int = 5) -> dict[str, Any]:
    """Fetch up to limit references and citations for an arXiv paper."""
    paper_id = _arxiv_id(paper_id)
    if not paper_id or limit < 0:
        raise ValueError("A paper ID and non-negative limit are required")
    graph = {
        "paper_id": paper_id,
        "title": "",
        "year": None,
        "citation_count": None,
        "references": [],
        "citations": [],
    }
    key = Settings().semantic_scholar_api_key
    api_key = key.get_secret_value() if key else ""
    headers = {"x-api-key": api_key} if api_key else {}
    try:
        response = httpx.get(
            _GRAPH_URL + quote(paper_id, safe=""),
            params={"fields": _GRAPH_FIELDS},
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException:
        return {**graph, "error": "timeout"}
    except httpx.HTTPStatusError as exc:
        error = "rate_limited" if exc.response.status_code == 429 else "http_error"
        return {**graph, "error": error, "status_code": exc.response.status_code}
    except httpx.RequestError:
        return {**graph, "error": "network_error"}
    except ValueError:
        return {**graph, "error": "invalid_response"}

    if not isinstance(payload, dict):
        return {**graph, "error": "invalid_response"}
    graph.update(
        title=payload.get("title") or "",
        year=payload.get("year"),
        citation_count=payload.get("citationCount"),
    )
    for edge in ("references", "citations"):
        entries = payload.get(edge)
        if isinstance(entries, list):
            graph[edge] = [item for item in entries if isinstance(item, dict)][:limit]
    return graph


@cache
def _get_retriever(
    index_dir: str, embedding_backend: EmbeddingBackend, reranker_backend: RerankerBackend
) -> HybridRetriever:
    retriever = HybridRetriever(index_dir, embedding_backend, reranker_backend)
    if retriever.chunk_count == 0:
        retriever.index_chunks(
            [chunk for paper in load_sample_papers() for chunk in chunk_paper(paper)]
        )
    return retriever


def hybrid_search_fulltext(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve ranked local full-text passages and intact benchmark tables."""
    return _search_configured_local_index(query, top_k)


def _search_configured_local_index(
    query: str, top_k: int = 5, *, index_dir: Path | None = None
) -> list[dict[str, Any]]:
    if not query.strip() or top_k <= 0:
        return []
    settings = Settings(index_dir=index_dir) if index_dir is not None else Settings()
    index_dir = settings.index_dir.resolve()
    with local_index_lock(index_dir):
        retriever = _get_retriever(
            str(index_dir), settings.embedding_backend, settings.reranker_backend
        )
        min_score = (
            retriever.default_min_score()
            if retriever.chunk_count >= _MIN_CHUNKS_FOR_RELEVANCE_CUTOFF
            else None
        )
    return search_local_index(retriever, query, top_k, min_score=min_score)


def search_local_index(
    retriever: HybridRetriever, query: str, top_k: int = 5, *, min_score: float | None = None
) -> list[dict[str, Any]]:
    if not query.strip() or top_k <= 0:
        return []
    hits = retriever.search(query, top_k=top_k, candidate_k=max(20, top_k), min_score=min_score)
    return [hit.model_dump() for hit in hits]


def _markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return " ".join(str(value).splitlines()).replace("\\", "\\\\").replace("|", "\\|")


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    columns = ["paper_id", "method"]
    columns.extend(sorted({field for row in rows for field in row}.difference(_ROW_KEYS)))
    headers = " | ".join(_markdown_cell(column) for column in columns)
    divider = " | ".join("---" for _ in columns)
    lines = [f"| {headers} |", f"| {divider} |"]
    for row in rows:
        cells = " | ".join(_markdown_cell(row.get(column)) for column in columns)
        lines.append(f"| {cells} |")
    return "\n".join(lines)


def _canonical_benchmark(raw: str) -> tuple[str, str]:
    original = " ".join(raw.split())
    stripped = re.sub(r"\s*\([^)]*\)", "", raw).split(",")[0].split(";")[0]
    name = " ".join(stripped.split()) or original
    return name.casefold(), raw if name != original else ""


def reconcile_benchmark_tables(evidence_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Deduplicate benchmark evidence and report differing values for the same key."""
    observations = []
    for item in evidence_list:
        metrics = item.get("metric_table", item)
        if not isinstance(metrics, dict):
            continue
        benchmark = metrics.get("benchmark")
        paper_id = item.get("paper_id") or metrics.get("paper_id")
        method = metrics.get("method")
        if not all(
            isinstance(value, str) and value.strip() for value in (benchmark, paper_id, method)
        ):
            continue
        benchmark_key, variant = _canonical_benchmark(benchmark)
        values = {
            field: value
            for field, value in metrics.items()
            if field not in _ROW_KEYS and field not in _EVIDENCE_FIELDS and value is not None
        }
        if variant and "split" not in metrics:
            values["split"] = variant
        observations.append(
            {
                "benchmark": benchmark_key,
                "paper_id": paper_id.strip(),
                "method": method.strip(),
                "split_key": json.dumps(values.get("split"), ensure_ascii=False, sort_keys=True),
                "metrics": values,
            }
        )

    tables, conflicts = [], []
    frame = pd.DataFrame(observations, columns=[*_ROW_KEYS, "split_key", "metrics"])
    for benchmark, benchmark_group in frame.groupby("benchmark", sort=True):
        rows = []
        grouped = benchmark_group.groupby(["paper_id", "method", "split_key"], sort=True)
        for (paper_id, method, _), group in grouped:
            key = {"benchmark": benchmark, "paper_id": paper_id, "method": method}
            values: dict[str, list[Any]] = {}
            for metrics in group["metrics"]:
                for field, value in metrics.items():
                    choices = values.setdefault(field, [])
                    if value not in choices:
                        choices.append(value)
            rows.append({**key, **{field: choices[0] for field, choices in values.items()}})
            differences = {field: choices for field, choices in values.items() if len(choices) > 1}
            if differences:
                if "split" in values:
                    key["split"] = values["split"][0]
                conflicts.append({**key, "differences": differences})
        tables.append(
            {
                "benchmark": benchmark,
                "rows": rows,
                "markdown_table": _markdown_table(rows),
                "paper_ids": sorted({row["paper_id"] for row in rows}),
            }
        )
    return {"tables": tables, "conflicts": conflicts}


TOOL_FUNCTIONS = {
    function.__name__: function
    for function in (
        search_arxiv_metadata,
        get_citation_graph,
        hybrid_search_fulltext,
        reconcile_benchmark_tables,
        fetch_arxiv_fulltext,
    )
}


def _register_tool(function: Callable[..., Any]) -> None:
    @wraps(function)
    async def run_tool(**kwargs: Any) -> Any:
        return await asyncio.to_thread(function, **kwargs)

    mcp.add_tool(run_tool)


for _function in TOOL_FUNCTIONS.values():
    _register_tool(_function)


if __name__ == "__main__":
    mcp.run()
