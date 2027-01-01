"""Persistent BM25 and dense retrieval with rank fusion and reranking."""

import hashlib
import math
import os
import platform
import re
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal, Protocol

import chromadb
from filelock import FileLock
from pydantic import TypeAdapter, ValidationError
from rank_bm25 import BM25Okapi

from scholartree.config import EmbeddingBackend, RerankerBackend

from .chunker import DocumentChunk, load_sample_papers

_TOKEN_PATTERN = re.compile(r"[^\W_]+")
_HAN_RUN = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+)")
_METRIC_TERMS = frozenset(
    "accuracy benchmark citation cost f1 humaneval humanevalfix latency lite mmlu "
    "pass precision quality recall rate resolve score swe token tokens verified".split()
)
_CHUNK_LIST = TypeAdapter(list[DocumentChunk])
_BATCH_SIZE = 256


def _tokens(text: str) -> list[str]:
    tokens = []
    for index, part in enumerate(_HAN_RUN.split(text.casefold())):
        if index % 2:
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.extend(_TOKEN_PATTERN.findall(part))
    return tokens


def _retrieval_text(chunk: DocumentChunk) -> str:
    return f"{chunk.title}\n{chunk.section}\n{chunk.content}"


@cache
def _reference_frequencies() -> tuple[int, Counter[str]]:
    documents = [set(_tokens(paper["abstract"])) for paper in load_sample_papers()]
    return len(documents), Counter(term for document in documents for term in document)


def _auto_device() -> str:
    import torch

    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, query: str, chunks: list[DocumentChunk]) -> list[float]: ...


class BGEEmbedder:
    def __init__(self) -> None:
        self._model = None
        self._lock = Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    device = _auto_device()
                except ImportError as exc:
                    raise RuntimeError(
                        "BGE embeddings require pip install 'scholartree[ml]'"
                    ) from exc
                self._model = SentenceTransformer(
                    os.getenv("BGE_M3_MODEL", "BAAI/bge-m3"), device=device
                )
            return self._model.encode(
                texts,
                batch_size=int(os.getenv("BGE_BATCH_SIZE", "16")),
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()


class HashingTFIDFEmbedder:
    """Use fixed reference IDF so independently indexed batches share a vector space."""

    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        reference_count, frequencies = _reference_frequencies()
        embeddings = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for term, count in Counter(_tokens(text)).items():
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, byteorder="big") % self.dimensions
                idf = math.log((1 + reference_count) / (1 + frequencies[term])) + 1
                vector[bucket] += (1 + math.log(count)) * idf
            norm = math.sqrt(sum(value * value for value in vector))
            embeddings.append([value / norm for value in vector] if norm else vector)
        return embeddings


class BGEReranker:
    def __init__(self) -> None:
        self._model = None
        self._lock = Lock()

    def score(self, query: str, chunks: list[DocumentChunk]) -> list[float]:
        if not chunks:
            return []
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder

                    device = _auto_device()
                except ImportError as exc:
                    raise RuntimeError(
                        "BGE reranking requires pip install 'scholartree[ml]'"
                    ) from exc
                self._model = CrossEncoder(
                    os.getenv("BGE_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"), device=device
                )
            pairs = [(query, _retrieval_text(chunk)) for chunk in chunks]
            scores = self._model.predict(pairs, batch_size=16, show_progress_bar=False)
            return [float(score) for score in scores]


class LexicalReranker:
    def score(self, query: str, chunks: list[DocumentChunk]) -> list[float]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return [0.0] * len(chunks)
        query_terms = set(query_tokens)
        query_phrase = " ".join(query_tokens)
        scores = []
        for chunk in chunks:
            document_tokens = _tokens(_retrieval_text(chunk))
            matched = query_terms.intersection(document_tokens)
            score = len(matched) / len(query_terms)
            if chunk.chunk_type == "table":
                score += 0.2 * len(matched & _METRIC_TERMS)
                score += 0.2 * sum(term.isdigit() for term in matched)
                if f" {query_phrase} " in f" {' '.join(document_tokens)} ":
                    score += 0.25
            scores.append(score)
        return scores


class SearchResult(DocumentChunk):
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float
    rerank_score: float


def cap_chunks_per_paper(
    ranked: list[tuple[DocumentChunk, float]], *, max_chunks_per_paper: int
) -> list[tuple[DocumentChunk, float]]:
    """Keep each paper's first hits in their original ranking order."""
    if max_chunks_per_paper < 1:
        raise ValueError("max_chunks_per_paper must be positive")
    counts: Counter[str] = Counter()
    kept = []
    for item in ranked:
        paper_id = item[0].paper_id
        if counts[paper_id] < max_chunks_per_paper:
            kept.append(item)
            counts[paper_id] += 1
    return kept


def _tf_vector(chunk: DocumentChunk) -> dict[str, float]:
    counts = Counter(_tokens(_retrieval_text(chunk)))
    norm = math.sqrt(sum(count * count for count in counts.values()))
    return {term: count / norm for term, count in counts.items()}


def mmr_rerank(
    ranked: list[tuple[DocumentChunk, float]], *, top_k: int, lambda_mult: float = 0.7
) -> list[tuple[DocumentChunk, float]]:
    """Greedily balance relevance and TF cosine diversity, retaining original scores."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be in [0, 1]")
    if len(ranked) <= 1 or top_k <= 1:
        return ranked[:top_k]

    scores = [score for _, score in ranked]
    low, high = min(scores), max(scores)
    relevance = (
        [(score - low) / (high - low) for score in scores]
        if high > low
        else [1.0] * len(scores)
    )
    vectors = [_tf_vector(chunk) for chunk, _ in ranked]
    max_similarity = [0.0] * len(ranked)
    remaining = list(range(1, len(ranked)))
    selected = [0]
    while remaining and len(selected) < top_k:
        # Only the newest selection can increase a candidate's redundancy penalty.
        latest = vectors[selected[-1]]
        for i in remaining:
            similarity = math.fsum(
                weight * latest.get(term, 0.0) for term, weight in vectors[i].items()
            )
            max_similarity[i] = max(max_similarity[i], similarity)
        # max keeps the first tied index in the original ranking.
        best = max(
            remaining,
            key=lambda i: lambda_mult * relevance[i] - (1.0 - lambda_mult) * max_similarity[i],
        )
        selected.append(best)
        remaining.remove(best)
    return [ranked[i] for i in selected]


def adaptive_cutoff(
    reranked: list[tuple[DocumentChunk, float]],
    *,
    max_k: int,
    min_k: int = 1,
    score_drop_ratio: float = 0.65,
    max_logit_drop: float = 3.0,
) -> list[tuple[DocumentChunk, float]]:
    """Keep the leading score cluster from an already sorted ranking."""
    if not reranked or max_k <= 0:
        return []
    capped = reranked[:max_k]
    keep_min = min(max(min_k, 0), len(capped))
    top_score = capped[0][1]
    threshold = (
        top_score * score_drop_ratio if top_score > 0 else top_score - max_logit_drop
    )
    for index in range(keep_min, len(capped)):
        if capped[index][1] < threshold:
            return capped[:index]
    return capped


def local_index_lock(index_dir: Path) -> FileLock:
    """Coordinate local processes that open or write the same Chroma index."""
    index_dir = index_dir.resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(index_dir / ".index.lock", is_singleton=True)


class HybridRetriever:
    """Index one embedding backend per directory and keep a derived sparse snapshot."""

    def __init__(
        self,
        index_dir: str | Path,
        embedding_backend: EmbeddingBackend = "tfidf",
        reranker_backend: RerankerBackend = "lexical",
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        embedders = {"tfidf": HashingTFIDFEmbedder, "bge-m3": BGEEmbedder}
        rerankers = {"lexical": LexicalReranker, "bge-reranker": BGEReranker}
        if embedding_backend not in embedders or reranker_backend not in rerankers:
            raise ValueError("Unsupported embedding or reranking backend")
        self.embedder = embedder if embedder is not None else embedders[embedding_backend]()
        self.reranker = reranker if reranker is not None else rerankers[reranker_backend]()
        self.index_dir = Path(index_dir).resolve()
        self._corpus_path = self.index_dir / "bm25_corpus.json"
        self._corpus_version: tuple[int, int] | None = None
        self._chunks: dict[str, DocumentChunk] = {}
        self._bm25: BM25Okapi | None = None
        self._lock = local_index_lock(self.index_dir)
        with self._lock:
            self._client = chromadb.PersistentClient(
                path=str(self.index_dir),
                settings=chromadb.config.Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name="scholartree", embedding_function=None
            )
            stored_backend = (self._collection.metadata or {}).get("embedding_backend")
            if stored_backend is None and self._collection.count() == 0:
                self._collection.modify(metadata={"embedding_backend": embedding_backend})
            elif stored_backend != embedding_backend:
                raise ValueError(
                    f"Index {self.index_dir} uses embedding backend {stored_backend!r}. "
                    "Choose a separate index directory for a different embedding backend."
                )
            self._refresh_sparse_index()

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return self._collection.count()

    def _snapshot_version(self) -> tuple[int, int] | None:
        try:
            state = self._corpus_path.stat()
        except FileNotFoundError:
            return None
        return state.st_ino, state.st_mtime_ns

    def _publish_snapshot(self, chunks: dict[str, DocumentChunk]) -> None:
        with NamedTemporaryFile(dir=self.index_dir, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_bytes(_CHUNK_LIST.dump_json(list(chunks.values())))
            staged.replace(self._corpus_path)
        finally:
            staged.unlink(missing_ok=True)

    def _load_dense_documents(self) -> list[DocumentChunk]:
        chunks = []
        for offset in range(0, self._collection.count(), _BATCH_SIZE):
            batch = self._collection.get(
                offset=offset, limit=_BATCH_SIZE, include=["documents", "metadatas"]
            )
            for chunk_id, content, metadata in zip(
                batch["ids"], batch["documents"], batch["metadatas"], strict=True
            ):
                if metadata.get("year") == "":
                    metadata = {**metadata, "year": None}
                chunks.append(DocumentChunk(chunk_id=chunk_id, content=content, **metadata))
        return chunks

    def _set_sparse_index(self, chunks: dict[str, DocumentChunk]) -> None:
        self._chunks = dict(sorted(chunks.items()))
        corpus = [_tokens(_retrieval_text(chunk)) for chunk in self._chunks.values()]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None
        self._corpus_version = self._snapshot_version()

    def _refresh_sparse_index(self) -> None:
        version = self._snapshot_version()
        if version is not None and version == self._corpus_version:
            return
        try:
            documents = _CHUNK_LIST.validate_json(self._corpus_path.read_bytes())
        except (FileNotFoundError, ValidationError):
            documents = self._load_dense_documents()
            self._publish_snapshot({chunk.chunk_id: chunk for chunk in documents})
        self._set_sparse_index({chunk.chunk_id: chunk for chunk in documents})

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert unique chunk IDs and return the number of IDs provided."""
        incoming = {chunk.chunk_id: chunk.model_copy() for chunk in chunks}
        if not incoming:
            return 0
        with self._lock:
            self._refresh_sparse_index()
            updated = self._chunks | incoming
            # An interrupted write leaves a missing snapshot that can be rebuilt from Chroma.
            self._corpus_path.unlink()
            documents = list(incoming.values())
            for start in range(0, len(documents), _BATCH_SIZE):
                batch = documents[start : start + _BATCH_SIZE]
                self._collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch],
                    embeddings=self.embedder.embed([_retrieval_text(chunk) for chunk in batch]),
                    documents=[chunk.content for chunk in batch],
                    metadatas=[
                        {
                            **chunk.model_dump(exclude={"chunk_id", "content", "year"}),
                            "year": "" if chunk.year is None else chunk.year,
                        }
                        for chunk in batch
                    ],
                )
            self._publish_snapshot(updated)
            self._set_sparse_index(updated)
        return len(incoming)

    def default_min_score(self) -> float | None:
        if isinstance(self.reranker, LexicalReranker):
            return 0.5
        if isinstance(self.reranker, BGEReranker):
            return 0.0
        return None

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
        min_score: float | None = None,
        *,
        adaptive: bool = False,
        min_k: int = 1,
        score_drop_ratio: float = 0.65,
        max_chunks_per_paper: int | None = None,
        mmr_lambda: float | None = None,
        mode: Literal["hybrid", "bm25", "dense"] = "hybrid",
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        """Use RRF scores for filtering and reporting when the reranker is disabled."""
        if min(top_k, candidate_k, rrf_k) < 0:
            raise ValueError("top_k, candidate_k, and rrf_k must be non-negative")
        if min_k < 0:
            raise ValueError("min_k must be non-negative")
        if not 0.0 < score_drop_ratio <= 1.0:
            raise ValueError("score_drop_ratio must be in (0, 1]")
        if mode not in ("hybrid", "bm25", "dense"):
            raise ValueError("mode must be hybrid, bm25, or dense")
        if max_chunks_per_paper is not None and max_chunks_per_paper < 1:
            raise ValueError("max_chunks_per_paper must be positive")
        if mmr_lambda is not None and not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be in [0, 1]")
        query_tokens = _tokens(query)
        if not query_tokens or not top_k or not candidate_k:
            return []
        with self._lock:
            self._refresh_sparse_index()
            candidate_count = min(candidate_k, len(self._chunks))
            if not candidate_count:
                return []
            sparse_ids = []
            if mode != "dense" and self._bm25 is not None:
                scores = self._bm25.get_scores(query_tokens)
                ranked = sorted(zip(self._chunks, scores, strict=True), key=lambda item: -item[1])
                sparse_ids = [chunk_id for chunk_id, _ in ranked[:candidate_count]]
            dense_ids = []
            if mode != "bm25":
                dense = self._collection.query(
                    query_embeddings=self.embedder.embed([query]),
                    n_results=candidate_count,
                    include=[],
                )
                dense_ids = dense["ids"][0]
            sparse_ranks = {chunk_id: rank for rank, chunk_id in enumerate(sparse_ids, 1)}
            dense_ranks = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, 1)}
            fusion = {
                chunk_id: sum(
                    1 / (rrf_k + ranks[chunk_id])
                    for ranks in (sparse_ranks, dense_ranks)
                    if chunk_id in ranks
                )
                for chunk_id in sparse_ranks.keys() | dense_ranks.keys()
            }
            fused_ids = sorted(fusion, key=lambda chunk_id: (-fusion[chunk_id], chunk_id))
            candidates = [self._chunks[chunk_id] for chunk_id in fused_ids[:candidate_count]]
        if use_reranker:
            rerank_scores = self.reranker.score(query, candidates)
            reranked = sorted(
                zip(candidates, rerank_scores, strict=True),
                key=lambda item: (-item[1], -fusion[item[0].chunk_id], item[0].chunk_id),
            )
        else:
            reranked = [(chunk, fusion[chunk.chunk_id]) for chunk in candidates]
        if min_score is not None:
            reranked = [(chunk, score) for chunk, score in reranked if score >= min_score]
        if max_chunks_per_paper is not None:
            reranked = cap_chunks_per_paper(reranked, max_chunks_per_paper=max_chunks_per_paper)
        if adaptive:
            # Cut on descending relevance before MMR can change the score order.
            max_k = top_k if mmr_lambda is None else min(len(reranked), 2 * top_k)
            reranked = adaptive_cutoff(
                reranked, max_k=max_k, min_k=min_k, score_drop_ratio=score_drop_ratio
            )
        if mmr_lambda is not None:
            selected = mmr_rerank(reranked, top_k=top_k, lambda_mult=mmr_lambda)
        else:
            selected = reranked[:top_k]
        return [
            SearchResult(
                **chunk.model_dump(),
                bm25_rank=sparse_ranks.get(chunk.chunk_id),
                dense_rank=dense_ranks.get(chunk.chunk_id),
                rrf_score=fusion[chunk.chunk_id],
                rerank_score=score,
            )
            for chunk, score in selected
        ]
