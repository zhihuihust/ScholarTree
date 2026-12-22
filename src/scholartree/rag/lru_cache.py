"""A bounded, process-safe cache of downloaded paper chunks."""

import json
import math
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from filelock import FileLock

from .chunker import DocumentChunk
from .hybrid_retriever import LexicalReranker, SearchResult, adaptive_cutoff

_DEFAULT_MAX_PAPERS = 300
_DEFAULT_MAX_MB = 200
_MB = 1024 * 1024


def _filename(paper_id: str) -> str:
    return f"{paper_id.replace('/', '_')}.json"


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def _valid_chunks(chunks: Any, paper_id: str) -> bool:
    return isinstance(chunks, list) and all(
        isinstance(chunk, dict)
        and chunk.get("paper_id") == paper_id
        and all(
            isinstance(chunk.get(key), str)
            for key in ("chunk_id", "section", "chunk_type", "content")
        )
        for chunk in chunks
    )


class LRUPaperCache:
    def __init__(
        self,
        cache_dir: str | Path,
        *,
        max_papers: int = _DEFAULT_MAX_PAPERS,
        max_bytes: int = _DEFAULT_MAX_MB * _MB,
    ) -> None:
        if max_papers < 1 or max_bytes < 1:
            raise ValueError("max_papers and max_bytes must be positive")
        self.cache_dir = Path(cache_dir).resolve()
        self.max_papers = max_papers
        self.max_bytes = max_bytes
        self._manifest = self.cache_dir / ".lru_index.json"
        self._lock = FileLock(self.cache_dir / ".lru.lock", is_singleton=True)

    @classmethod
    def from_env(cls) -> "LRUPaperCache":
        try:
            max_papers = int(os.getenv("SCHOLARTREE_ARXIV_CACHE_MAX_PAPERS", ""))
            if max_papers < 1:
                raise ValueError
        except ValueError:
            max_papers = _DEFAULT_MAX_PAPERS
        try:
            max_bytes = int(float(os.getenv("SCHOLARTREE_ARXIV_CACHE_MAX_MB", "")) * _MB)
            if max_bytes < 1:
                raise ValueError
        except (ValueError, OverflowError):
            max_bytes = _DEFAULT_MAX_MB * _MB
        return cls(
            os.getenv("SCHOLARTREE_ARXIV_CACHE_DIR", "data/arxiv_cache"),
            max_papers=max_papers,
            max_bytes=max_bytes,
        )

    def _write_json(self, path: Path, payload: Any) -> None:
        staged = None
        try:
            with NamedTemporaryFile(
                dir=self.cache_dir, prefix=".lru-", mode="w", encoding="utf-8", delete=False
            ) as stream:
                staged = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False)
            staged.replace(path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    def _save_entries(self, entries: dict[str, dict[str, Any]]) -> None:
        self._write_json(self._manifest, {"entries": entries})

    def _load_entries(self) -> dict[str, dict[str, Any]]:
        """Reconcile legacy files and recover from interrupted writes under the lock."""
        manifest = _read_json(self._manifest)
        stored = manifest.get("entries") if isinstance(manifest, dict) else None
        stored = stored if isinstance(stored, dict) else {}
        by_filename = {
            entry["filename"]: (paper_id, entry)
            for paper_id, entry in stored.items()
            if isinstance(entry, dict) and entry.get("filename") == _filename(paper_id)
        }
        entries = {}
        for path in self.cache_dir.glob("*.json"):
            if path.name.startswith(".") or not path.is_file():
                continue
            stat = path.stat()
            if path.name in by_filename:
                paper_id, entry = by_filename[path.name]
                accessed = entry.get("last_accessed_at")
                if not isinstance(accessed, (int, float)) or not math.isfinite(accessed):
                    accessed = stat.st_mtime
            else:
                # Read the original ID to recover legacy arXiv IDs containing a slash.
                chunks = _read_json(path)
                paper_id = path.stem
                if isinstance(chunks, list) and chunks and isinstance(chunks[0], dict):
                    original_id = chunks[0].get("paper_id")
                    if isinstance(original_id, str) and _filename(original_id) == path.name:
                        paper_id = original_id
                accessed = stat.st_mtime
            entries[paper_id] = {
                "filename": path.name,
                "size_bytes": stat.st_size,
                "last_accessed_at": accessed,
            }
        if entries != stored:
            self._save_entries(entries)
        return entries

    def get(self, paper_id: str) -> list[dict[str, Any]] | None:
        if not self.cache_dir.is_dir():
            return None
        with self._lock:
            entries = self._load_entries()
            if paper_id not in entries:
                return None
            chunks = _read_json(self.cache_dir / entries[paper_id]["filename"])
            if not _valid_chunks(chunks, paper_id):
                return None
            entries[paper_id]["last_accessed_at"] = time.time()
            self._save_entries(entries)
            return chunks

    def put(self, paper_id: str, chunks: list[dict[str, Any]]) -> list[str]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            entries = self._load_entries()
            path = self.cache_dir / _filename(paper_id)
            self._write_json(path, chunks)
            # A corrupt legacy file may have been adopted under its sanitized stem.
            # Keep a single manifest entry per physical file when replacing it.
            for key in list(entries):
                if key != paper_id and entries[key]["filename"] == path.name:
                    del entries[key]
            entries[paper_id] = {
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "last_accessed_at": time.time(),
            }
            total_bytes = sum(entry["size_bytes"] for entry in entries.values())
            evicted = []
            for victim in sorted(entries, key=lambda key: (entries[key]["last_accessed_at"], key)):
                if len(entries) <= self.max_papers and total_bytes <= self.max_bytes:
                    break
                if victim == paper_id:
                    continue
                entry = entries[victim]
                (self.cache_dir / entry["filename"]).unlink(missing_ok=True)
                total_bytes -= entry["size_bytes"]
                del entries[victim]
                evicted.append(victim)
            self._save_entries(entries)
            return evicted

    def stats(self) -> dict[str, int]:
        if not self.cache_dir.is_dir():
            return {"papers": 0, "bytes": 0}
        with self._lock:
            entries = self._load_entries()
            return {
                "papers": len(entries),
                "bytes": sum(entry["size_bytes"] for entry in entries.values()),
            }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.5,
        adaptive: bool = False,
        score_drop_ratio: float = 0.65,
    ) -> list[dict[str, Any]]:
        if not query.strip() or top_k <= 0 or not self.cache_dir.is_dir():
            return []
        reranker = LexicalReranker()
        ranked: list[tuple[DocumentChunk, float]] = []
        with self._lock:
            entries = self._load_entries()
            # Score one paper at a time and retain only the best top_k chunks.
            for paper_id, entry in entries.items():
                chunks = _read_json(self.cache_dir / entry["filename"])
                if not _valid_chunks(chunks, paper_id):
                    continue
                documents = [
                    DocumentChunk(
                        chunk_id=chunk["chunk_id"],
                        paper_id=paper_id,
                        title=chunk["title"] if isinstance(chunk.get("title"), str) else paper_id,
                        year=chunk["year"] if type(chunk.get("year")) is int else None,
                        section=chunk["section"],
                        chunk_type="table" if chunk["chunk_type"] == "table" else "text",
                        content=chunk["content"],
                    )
                    for chunk in chunks
                ]
                scores = reranker.score(query, documents)
                ranked.extend(
                    (chunk, score)
                    for chunk, score in zip(documents, scores, strict=True)
                    if score >= min_score
                )
                ranked.sort(key=lambda hit: (-hit[1], hit[0].chunk_id))
                del ranked[top_k:]
            if adaptive:
                ranked = adaptive_cutoff(ranked, max_k=top_k, score_drop_ratio=score_drop_ratio)
            if ranked:
                now = time.time()
                for chunk, _ in ranked:
                    entries[chunk.paper_id]["last_accessed_at"] = now
                self._save_entries(entries)
        return [
            {
                **SearchResult(
                    **chunk.model_dump(), rrf_score=0.0, rerank_score=score
                ).model_dump(),
                "source": "arxiv_cache",
            }
            for chunk, score in ranked
        ]
