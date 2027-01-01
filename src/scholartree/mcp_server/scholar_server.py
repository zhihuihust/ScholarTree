"""FastMCP tools for academic metadata, evidence retrieval, and reconciliation."""

import asyncio
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from functools import cache, wraps
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import arxiv
import httpx
import pandas as pd
from mcp.server.fastmcp import FastMCP

from scholartree.config import EmbeddingBackend, RerankerBackend, Settings
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import HybridRetriever, _tokens, local_index_lock
from scholartree.rag.lru_cache import LRUPaperCache
from scholartree.resilience import CircuitBreaker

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
_FULLTEXT_MISS_UNTIL: dict[str, float] = {}
_FULLTEXT_MISS_TTL_SECONDS = 300.0
_FULLTEXT_MISS_LOCK = threading.Lock()
_OPENALEX_HEADERS = {"User-Agent": "ScholarTree/1.0 (mailto:research@scholartree.local)"}
_OPENALEX_BREAKER = CircuitBreaker("openalex")
_ARXIV_BREAKER = CircuitBreaker("arxiv", failure_threshold=1)
_S2_BREAKER = CircuitBreaker("semantic_scholar")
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


def reset_circuit_breakers() -> None:
    for breaker in (_OPENALEX_BREAKER, _ARXIV_BREAKER, _S2_BREAKER):
        breaker.reset()


def _arxiv_id(paper_id: str) -> str:
    value = re.sub(
        r"^(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|html|pdf)/)",
        "",
        paper_id.strip(),
        flags=re.I,
    ).removesuffix(".pdf")
    return re.sub(r"v\d+$", "", value, flags=re.I)


def _arxiv_base_url() -> str:
    base = os.getenv("SCHOLARTREE_ARXIV_BASE_URL") or "https://arxiv.org"
    return base.strip().rstrip("/") or "https://arxiv.org"


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, ""))
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def _fetch_bounded(url: str, *, total_timeout: float, max_bytes: int) -> bytes | None:
    deadline = time.monotonic() + total_timeout
    result = None

    def read() -> None:
        nonlocal result
        try:
            with httpx.stream(
                "GET",
                url,
                timeout=httpx.Timeout(min(8.0, total_timeout), connect=min(6.0, total_timeout)),
                follow_redirects=True,
                headers={"User-Agent": "ScholarTree/1.0"},
            ) as response:
                if response.status_code != 200 or time.monotonic() > deadline:
                    return
                try:
                    content_length = int(response.headers.get("Content-Length", ""))
                except ValueError:
                    content_length = 0
                if content_length > max_bytes:
                    return
                buf = bytearray()
                for chunk in response.iter_bytes():
                    if time.monotonic() > deadline:
                        return
                    if len(buf) + len(chunk) > max_bytes:
                        logger.warning("Download exceeded %d byte limit for %s", max_bytes, url)
                        return
                    buf.extend(chunk)
                result = bytes(buf) or None
        except (httpx.HTTPError, httpx.InvalidURL, OSError):
            result = None

    # HTTPX timeouts apply to individual I/O operations. A blocked sync read
    # can outlive our deadline, so let the worker close the stream when it resumes.
    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(max(0.0, deadline - time.monotonic()))
    if worker.is_alive() or time.monotonic() > deadline:
        logger.warning("Download exceeded %.1fs wall-clock limit for %s", total_timeout, url)
        return None
    return result


def _openalex_locations(item: dict[str, Any]) -> list[dict[str, Any]]:
    locations = item.get("locations")
    if not isinstance(locations, list):
        return []
    return [loc for loc in locations if isinstance(loc, dict)]


def _openalex_oa_pdf_url(paper_id: str) -> str | None:
    try:
        response = httpx.get(
            f"https://api.openalex.org/works/https://doi.org/10.48550/arXiv.{paper_id}",
            params={"select": "open_access,locations"},
            headers=_OPENALEX_HEADERS,
            timeout=5.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for loc in _openalex_locations(payload):
        if _non_arxiv_http_url(loc.get("pdf_url")):
            return loc["pdf_url"]
    access = payload.get("open_access")
    oa_url = access.get("oa_url") if isinstance(access, dict) else None
    if _non_arxiv_http_url(oa_url):
        parts = urlsplit(oa_url)
        if re.search(r"\.pdf\b|/(?:pdf|full[-_]?text|download)\b", parts.path, re.I):
            return oa_url
    return None


def _non_arxiv_http_url(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url)
        return (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and not parts.hostname.rstrip(".").endswith("arxiv.org")
        )
    except ValueError:
        return False


def _download_pdf(url: str, timeout: float) -> list[dict[str, Any]]:
    data = _fetch_bounded(url, total_timeout=timeout, max_bytes=10 * 1024 * 1024)
    if data:
        try:
            return pdf_chunks(data)
        except Exception as exc:
            logger.warning("PDF could not be read for %s (%s)", url, type(exc).__name__)
    return []


def _download_fulltext(paper_id: str) -> list[dict[str, Any]]:
    base = _arxiv_base_url()
    html = _fetch_bounded(
        f"{base}/html/{paper_id}",
        total_timeout=_env_float("SCHOLARTREE_ARXIV_HTML_TIMEOUT", 12.0),
        max_bytes=4 * 1024 * 1024,
    )
    if html:
        try:
            if chunks := html_chunks(html.decode("utf-8", errors="replace")):
                return chunks
        except Exception as exc:
            logger.warning("arXiv HTML could not be read for %s (%s)", paper_id, type(exc).__name__)
    pdf_timeout = _env_float("SCHOLARTREE_ARXIV_PDF_TIMEOUT", 22.0)
    pdf_url = f"{base}/pdf/{paper_id}.pdf"
    if chunks := _download_pdf(pdf_url, pdf_timeout):
        return chunks
    if (oa_pdf := _openalex_oa_pdf_url(paper_id)) and oa_pdf != pdf_url:
        return _download_pdf(oa_pdf, 15.0)
    return []


def fetch_arxiv_fulltext(paper_id: str, query: str = "", top_k: int = 5) -> list[dict[str, Any]]:
    """Fetch ranked sections or tables from an arXiv article, with per-page PDF fallback."""
    paper_id = _arxiv_id(paper_id).casefold()
    if not paper_id or top_k <= 0:
        return []
    url = f"https://arxiv.org/abs/{paper_id}"
    unavailable = [{"paper_id": paper_id, "error": "fulltext_unavailable", "url": url}]
    if not _ARXIV_ID.fullmatch(paper_id):
        return unavailable
    cache = LRUPaperCache.from_env()
    try:
        chunks = cache.get(paper_id) or []
    except OSError:
        logger.warning("Could not read the arXiv full-text cache")
        chunks = []
    if not chunks:
        with _FULLTEXT_MISS_LOCK:
            if time.monotonic() < _FULLTEXT_MISS_UNTIL.get(paper_id, 0.0):
                return unavailable
        chunks = _download_fulltext(paper_id)
        if not chunks:
            with _FULLTEXT_MISS_LOCK:
                now = time.monotonic()
                for expired in [key for key, until in _FULLTEXT_MISS_UNTIL.items() if until <= now]:
                    del _FULLTEXT_MISS_UNTIL[expired]
                _FULLTEXT_MISS_UNTIL[paper_id] = now + _FULLTEXT_MISS_TTL_SECONDS
            return unavailable
        with _FULLTEXT_MISS_LOCK:
            _FULLTEXT_MISS_UNTIL.pop(paper_id, None)
        for chunk in chunks:
            chunk.update(
                chunk_id=f"{paper_id}::fulltext_{chunk.pop('chunk_suffix')}",
                paper_id=paper_id,
                title=chunk["title"] or f"arXiv:{paper_id}",
                source="arxiv_fulltext",
                url=url,
            )
        try:
            cache.put(paper_id, chunks)
        except OSError:
            logger.warning("Could not write the arXiv full-text cache")
    terms = set(_tokens(query))
    if query.strip():
        table_query = bool(terms & _TABLE_TERMS) or any(term in query for term in _TABLE_TERMS_ZH)

        def score(chunk: dict[str, Any]) -> float:
            headings = set(_tokens(chunk["section"]))
            body = set(_tokens(chunk["content"]))
            overlap = len(terms & body) + 0.5 * len(terms & headings)
            return overlap + (1.5 if table_query and chunk["chunk_type"] == "table" else 0)

        ranked = [(score(chunk), index, chunk) for index, chunk in enumerate(chunks)]
        if max(item[0] for item in ranked) > 0:
            ranked.sort(key=lambda item: (-item[0], item[1]))
            chunks = [chunk for _, _, chunk in ranked]
        else:
            tables = [chunk for chunk in chunks if chunk["chunk_type"] == "table"][:2]
            ordered = {}
            for chunk in [*tables, chunks[0], chunks[-1], *chunks]:
                ordered.setdefault(chunk["chunk_id"], chunk)
            chunks = list(ordered.values())
    return chunks[:top_k]


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    if not isinstance(inverted_index, dict):
        return ""
    words = {}
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            return ""
        for position in positions:
            if type(position) is not int or position < 0 or position in words:
                return ""
            words[position] = word
    return " ".join(" ".join(words[position] for position in sorted(words)).split())


def _extract_openalex_arxiv_id(item: dict[str, Any]) -> str:
    doi = item.get("doi")
    if isinstance(doi, str):
        match = re.fullmatch(r"(?:https?://doi\.org/)?10\.48550/arxiv\.(.+)", doi.strip(), re.I)
        if match and _ARXIV_ID.fullmatch(paper_id := _arxiv_id(match[1])):
            return paper_id.casefold()

    access = item.get("open_access")
    urls = [access.get("oa_url")] if isinstance(access, dict) else []
    locations = _openalex_locations(item)
    primary = item.get("primary_location")
    if isinstance(primary, dict):
        locations.insert(0, primary)
    for loc in locations:
        urls.extend((loc.get("pdf_url"), loc.get("landing_page_url")))
    for url in urls:
        if not isinstance(url, str):
            continue
        try:
            parts = urlsplit(url)
        except ValueError:
            continue
        if parts.hostname not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            continue
        match = re.fullmatch(r"/(?:abs|pdf|html)/(.+?)/?", parts.path, re.I)
        if match and _ARXIV_ID.fullmatch(paper_id := _arxiv_id(match[1])):
            return paper_id.casefold()
    return ""


def _record_http_status(breaker: CircuitBreaker, status: int) -> None:
    if status == 429 or status >= 500:
        breaker.record_failure()
    else:
        breaker.release_probe()


def _search_entries(
    breaker: CircuitBreaker, field: str, url: str, **kwargs: Any
) -> list[Any]:
    """Record the outcome of an admitted metadata search, including valid empty lists."""
    try:
        response = httpx.get(url, **kwargs)
        if response.status_code != 200:
            _record_http_status(breaker, response.status_code)
            return []
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        _record_http_status(breaker, exc.response.status_code)
        return []
    except (httpx.HTTPError, OSError, ValueError):
        breaker.record_failure()
        return []
    entries = payload.get(field) if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        breaker.record_failure()
        return []
    breaker.record_success()
    return entries


def _openalex_search(query: str, max_results: int) -> list[dict[str, Any]]:
    if max_results <= 0 or not _OPENALEX_BREAKER.allow_request():
        return []
    entries = _search_entries(
        _OPENALEX_BREAKER,
        "results",
        "https://api.openalex.org/works",
        params={
            "search": query,
            "per-page": min(max(max_results * 2, 10), 25),
            "select": "id,doi,title,publication_year,abstract_inverted_index,"
            "authorships,primary_location,open_access,locations",
        },
        headers=_OPENALEX_HEADERS,
        timeout=8.0,
    )
    results = []
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("title"), str):
            continue
        title = item["title"].strip()
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        if not title or not abstract:
            continue
        arxiv_id = _extract_openalex_arxiv_id(item)
        doi = item["doi"].strip() if isinstance(item.get("doi"), str) else ""
        work_url = item["id"].strip() if isinstance(item.get("id"), str) else ""
        paper_id = (
            arxiv_id
            or re.sub(r"^https?://doi\.org/", "", doi, flags=re.I)
            or work_url.rstrip("/").rsplit("/", 1)[-1]
        )
        if not paper_id:
            continue
        authorships = item.get("authorships")
        authors = []
        if isinstance(authorships, list):
            for authorship in authorships:
                author = authorship.get("author") if isinstance(authorship, dict) else None
                if isinstance(author, dict) and isinstance(author.get("display_name"), str):
                    authors.append(author["display_name"])
        year = item.get("publication_year")
        year = year if type(year) is int else None
        results.append(
            {
                "paper_id": paper_id,
                "chunk_id": f"{paper_id}::abstract",
                "chunk_type": "abstract",
                "source": "arxiv" if arxiv_id else "openalex",
                "title": title,
                "abstract": abstract,
                "content": f"{title}\n\n{abstract}",
                "year": year,
                "published_year": year,
                "authors": authors,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (doi or work_url),
            }
        )
        if len(results) >= max_results:
            break
    return results


def _semantic_scholar_search(query: str, max_results: int) -> list[dict[str, Any]]:
    key = Settings().semantic_scholar_api_key
    api_key = key.get_secret_value() if key else ""
    headers = {"x-api-key": api_key} if api_key else {}
    if not _S2_BREAKER.allow_request():
        return []
    entries = _search_entries(
        _S2_BREAKER,
        "data",
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": query,
            "limit": min(max(max_results, 1), 20),
            "fields": "title,abstract,year,authors,externalIds,url",
        },
        headers=headers,
        timeout=10.0,
    )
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


def _huggingface_papers_search(query: str, max_results: int) -> list[dict[str, Any]]:
    payload = None
    endpoint = (os.getenv("HF_ENDPOINT") or "").strip().rstrip("/")
    for base in dict.fromkeys((endpoint, "https://huggingface.co", "https://hf-mirror.com")):
        if not base:
            continue
        try:
            response = httpx.get(
                f"{base}/api/papers/search",
                params={"q": query},
                headers={"User-Agent": "ScholarTree/1.0"},
                timeout=httpx.Timeout(6.0, connect=3.5),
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


def _arxiv_search(query: str, max_results: int) -> list[dict[str, Any]]:
    global _LAST_ARXIV_AT
    # Skip the rate-limit queue during cooldown, then recheck after waiting for the lock.
    if not _ARXIV_BREAKER.allow_request():
        return []
    results = []
    with _ARXIV_LOCK:
        if _ARXIV_BREAKER.state == "open":
            return []
        try:
            client = arxiv.Client(
                page_size=min(max(max_results, 1), 25),
                delay_seconds=1.5,
                num_retries=0,
            )
            _bound_arxiv_timeout(client, timeout=6.0)
            search = arxiv.Search(query=query, max_results=max_results)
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
                _ARXIV_BREAKER.record_failure()
                return []
        except BaseException:
            _ARXIV_BREAKER.release_probe()
            raise
        _ARXIV_BREAKER.record_success()
    return results


def search_arxiv_metadata(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search arXiv for papers by title, abstract, authors, or keywords."""
    query = query.strip()
    if not query or max_results <= 0:
        return []
    primary = (os.getenv("SCHOLARTREE_SEARCH_PRIMARY") or "arxiv").strip().casefold()
    if primary == "openalex" and (results := _openalex_search(query, max_results)):
        return results
    results = _arxiv_search(query, max_results)
    if results:
        return results
    fallbacks = [_huggingface_papers_search, _semantic_scholar_search, _europe_pmc_search]
    if primary != "openalex":
        fallbacks.insert(0, _openalex_search)
    for provider in fallbacks:
        if results := provider(query, max_results):
            return results
    return []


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
    if not _S2_BREAKER.allow_request():
        return {**graph, "error": "circuit_open"}
    try:
        response = httpx.get(
            _GRAPH_URL + quote(paper_id, safe=""),
            params={"fields": _GRAPH_FIELDS},
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 404:
            _S2_BREAKER.record_success()
        else:
            _record_http_status(_S2_BREAKER, status)
        error = "rate_limited" if status == 429 else "http_error"
        return {**graph, "error": error, "status_code": status}
    except httpx.HTTPError as exc:
        _S2_BREAKER.record_failure()
        error = "timeout" if isinstance(exc, httpx.TimeoutException) else "network_error"
        return {**graph, "error": error}
    except ValueError:
        _S2_BREAKER.record_failure()
        return {**graph, "error": "invalid_response"}

    if not isinstance(payload, dict):
        _S2_BREAKER.record_failure()
        return {**graph, "error": "invalid_response"}
    _S2_BREAKER.record_success()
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


def _cache_search_enabled() -> bool:
    return os.getenv("SCHOLARTREE_ENABLE_CACHE_SEARCH", "1").strip().casefold() not in {
        "0", "false", "no"
    }


def _search_configured_local_index(
    query: str,
    top_k: int = 5,
    *,
    index_dir: Path | None = None,
    max_chunks_per_paper: int | None = 2,
) -> list[dict[str, Any]]:
    if not query.strip() or top_k <= 0:
        return []
    settings = Settings(index_dir=index_dir) if index_dir is not None else Settings()
    index_dir = settings.index_dir.resolve()
    with local_index_lock(index_dir):
        retriever = _get_retriever(
            str(index_dir), settings.embedding_backend, settings.reranker_backend
        )
        adaptive = retriever.chunk_count >= _MIN_CHUNKS_FOR_RELEVANCE_CUTOFF
        min_score = retriever.default_min_score() if adaptive else None
    hits = search_local_index(
        retriever,
        query,
        top_k,
        min_score=min_score,
        adaptive=adaptive,
        max_chunks_per_paper=max_chunks_per_paper,
    )
    if _cache_search_enabled():
        cache = LRUPaperCache.from_env()
        if cache.cache_dir.is_dir():
            try:
                cache_hits = cache.search(query, top_k=top_k, min_score=0.5, adaptive=adaptive)
            except OSError:
                logger.warning("Could not search the arXiv full-text cache")
                return hits
            merged = {hit["chunk_id"]: hit for hit in cache_hits}
            merged.update({hit["chunk_id"]: hit for hit in hits})
            hits = sorted(merged.values(), key=lambda hit: (-hit["rerank_score"], hit["chunk_id"]))
            if max_chunks_per_paper is not None:
                counts: Counter[str] = Counter()
                capped = []
                for hit in hits:
                    counts[hit["paper_id"]] += 1
                    if counts[hit["paper_id"]] <= max_chunks_per_paper:
                        capped.append(hit)
                hits = capped
    return hits[:top_k]


def search_local_index(
    retriever: HybridRetriever,
    query: str,
    top_k: int = 5,
    *,
    min_score: float | None = None,
    adaptive: bool = False,
    max_chunks_per_paper: int | None = 2,
) -> list[dict[str, Any]]:
    if not query.strip() or top_k <= 0:
        return []
    hits = retriever.search(
        query,
        top_k=top_k,
        candidate_k=max(20, top_k),
        min_score=min_score,
        adaptive=adaptive,
        max_chunks_per_paper=max_chunks_per_paper,
    )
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
