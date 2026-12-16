"""Structured research events and a paper-level index of tool results."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from time import monotonic
from typing import Any
from urllib.parse import quote

from scholartree.models.het import HETNode

EventCallback = Callable[[dict[str, Any]], None]
PaperCallback = Callable[[list[dict[str, Any]], str | None], None]
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?", re.I)
_TOOL_SOURCES = {
    "search_arxiv_metadata": "arxiv",
    "fetch_arxiv_fulltext": "arxiv_fulltext",
    "hybrid_search_fulltext": "local_rag",
    "get_citation_graph": "semantic_scholar",
}


def emit(
    callback: EventCallback | None,
    event_type: str,
    step_id: str,
    node_id: str,
    *,
    started: float | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    **payload: Any,
) -> None:
    if callback is not None:
        callback(
            {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "type": event_type,
                "step_id": step_id,
                "node_id": node_id,
                "duration_ms": 0 if started is None else round((monotonic() - started) * 1000),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **payload,
            }
        )


def node_metadata(node: HETNode) -> dict[str, Any]:
    return node.model_dump(exclude={"local_observations", "evidence_e", "summary_h"})


def node_finished(
    callback: EventCallback | None, node: HETNode, step_id: str, reasoning: str, **metrics: Any
) -> None:
    emit(
        callback,
        "node_confirmed" if node.status == "leaf_confirmed" else "node_aborted",
        step_id,
        node.node_id,
        summary_h=node.summary_h,
        evidence_count=len(node.evidence_e),
        reasoning=reasoning,
        **metrics,
    )


def tool_result_counts(result: Any) -> tuple[int, str | None]:
    hits = result if isinstance(result, list) else [result]
    errors = [
        hit["error"]
        for hit in hits
        if isinstance(hit, dict) and hit.get("error") and not hit.get("content")
    ]
    hits_count = len(hits) - len(errors)
    return hits_count, errors[0] if errors and not hits_count else None


def summarize_papers(tool_name: str, result: Any) -> list[dict[str, Any]]:
    source = _TOOL_SOURCES.get(tool_name)
    if not source:
        return []
    hits = result if isinstance(result, list) else [result]
    if source == "semantic_scholar" and isinstance(result, dict) and not result.get("error"):
        hits = [result, *result.get("references", []), *result.get("citations", [])]

    papers = {}
    for hit in hits:
        if not isinstance(hit, dict) or hit.get("error"):
            continue
        external = hit.get("externalIds") or {}
        paper_id = external.get("ArXiv") or hit.get("paper_id")
        title = hit.get("title") or hit.get("paper_title") or ""
        url = hit.get("url") or ""
        if paper_id:
            candidate = re.sub(r"^arxiv:", "", str(paper_id), flags=re.I)
            if _ARXIV_ID.fullmatch(candidate):
                paper_id = re.sub(r"v\d+$", "", candidate, flags=re.I).casefold()
                url = url or f"https://arxiv.org/abs/{quote(paper_id)}"
        elif hit.get("paperId"):
            sid = hit["paperId"]
            paper_id = f"s2:{sid}"
            url = url or f"https://www.semanticscholar.org/paper/{quote(sid, safe='')}"
        elif title and source == "semantic_scholar":
            digest = sha256(title.casefold().encode()).hexdigest()[:16]
            paper_id = f"s2-title:{digest}"
        if not paper_id:
            continue
        snippet = " ".join((hit.get("abstract") or hit.get("content") or "").split())
        papers.setdefault(
            paper_id,
            {
                "paper_id": paper_id,
                "title": title,
                "year": hit.get("year") or hit.get("published_year"),
                "source": source,
                "url": url,
                "snippet": snippet[:320] + ("…" if len(snippet) > 320 else ""),
            },
        )
    return list(papers.values())


def merge_papers(
    index: dict[str, dict[str, Any]], papers: list[dict[str, Any]], node_id: str | None
) -> None:
    for paper in papers:
        entry = index.setdefault(paper["paper_id"], {**paper, "sources": [], "node_ids": []})
        for key in ("title", "year", "url", "snippet"):
            if not entry[key] and paper[key]:
                entry[key] = paper[key]
        if paper["source"] not in entry["sources"]:
            entry["sources"].append(paper["source"])
        if node_id is None:
            entry["flat"] = True
        elif node_id not in entry["node_ids"]:
            entry["node_ids"].append(node_id)
