"""Benchmark local retrieval against native QASPER evidence annotations."""

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from pydantic import TypeAdapter

from scholartree.rag.chunker import DocumentChunk
from scholartree.rag.hybrid_retriever import HybridRetriever, SearchResult, _tokens

if __package__:
    from .build_qasper_index import _QASPER_ARCHIVES, _download_qasper_archive, _iter_qasper_archive
else:
    from build_qasper_index import _QASPER_ARCHIVES, _download_qasper_archive, _iter_qasper_archive


@dataclass(frozen=True)
class Example:
    paper_id: str
    question_id: str
    question: str
    search_query: str
    gold_chunks: set[str]

    def query(self, mode: str) -> str:
        return f"{self.search_query}: {self.question}" if mode == "anchored" else self.question


def resolve_archive(path: Path | None, no_download: bool) -> Path:
    url = _QASPER_ARCHIVES[0][0]
    if path is None:
        default_cache = Path.home() / ".cache" / "scholartree" / "qasper"
        cache = Path(os.getenv("SCHOLARTREE_QASPER_CACHE", default_cache))
        path = cache / Path(url).name
    if path.is_file():
        return path
    if no_download:
        raise FileNotFoundError(f"QASPER archive missing: {path}. Set --qasper-archive.")
    return _download_qasper_archive(url)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _match_evidence(
    qa: dict[str, Any], chunks: dict[str, tuple[str, set[str]]]
) -> set[str]:
    matches = set()
    for annotation in qa.get("answers", []):
        for text in annotation["answer"].get("evidence") or []:
            if not isinstance(text, str):
                continue
            evidence = _normalize(text)
            if not evidence or evidence.startswith("float selected"):
                continue
            tokens = set(_tokens(evidence))
            for chunk_id, (content, terms) in chunks.items():
                if evidence[:120] in content or (
                    len(tokens) >= 4 and len(tokens & terms) / len(tokens) >= 0.55
                ):
                    matches.add(chunk_id)
    return matches


def load_examples(index_dir: Path, archive: Path) -> list[Example]:
    """Match each QA only against passages belonging to its annotated paper."""
    corpus = (index_dir / "bm25_corpus.json").read_bytes()
    by_paper = defaultdict(list)
    for chunk in TypeAdapter(list[DocumentChunk]).validate_json(corpus):
        by_paper[chunk.paper_id].append(chunk)

    examples = []
    for name, stream in _iter_qasper_archive(archive):
        if not name.endswith(".json"):
            continue
        for paper_id, record in json.load(stream).items():
            if paper_id not in by_paper:
                continue
            chunks = {
                chunk.chunk_id: (_normalize(chunk.content), set(_tokens(chunk.content)))
                for chunk in by_paper[paper_id]
            }
            for qa in record.get("qas", []):
                question = (qa.get("question") or "").strip()
                if question and (gold := _match_evidence(qa, chunks)):
                    examples.append(
                        Example(
                            paper_id, qa["question_id"], question,
                            (qa.get("search_query") or "").strip(), gold,
                        )
                    )
    return sorted(examples, key=lambda example: (example.paper_id, example.question_id))


def compute_retrieval_metrics(
    rankings: list[list[SearchResult]],
    gold_papers: list[str],
    gold_chunks: list[set[str]],
    latencies_ms: list[float],
) -> dict[str, float]:
    """Average first-hit metrics across queries, counting empty rankings as misses."""
    if not len(rankings) == len(gold_papers) == len(gold_chunks) == len(latencies_ms):
        raise ValueError("Expected one gold paper, evidence set and latency per ranking")
    paper_ranks = []
    evidence_ranks = []
    unique = []
    monopoly = []
    for hits, paper, evidence in zip(rankings, gold_papers, gold_chunks, strict=True):
        paper_ranks.append(
            next((i for i, hit in enumerate(hits[:20], 1) if hit.paper_id == paper), 0)
        )
        evidence_ranks.append(
            next((i for i, hit in enumerate(hits[:20], 1) if hit.chunk_id in evidence), 0)
        )
        counts = Counter(hit.paper_id for hit in hits[:5])
        unique.append(len(counts))
        monopoly.append(max(counts.values(), default=0) >= 3)

    n = len(rankings) or 1
    metrics = {}
    for label, ranks in (("paper", paper_ranks), ("evidence", evidence_ranks)):
        for k in (5, 20):
            metrics[f"{label}_recall_at_{k}"] = sum(0 < rank <= k for rank in ranks) / n
        metrics[f"{label}_mrr_at_10"] = sum(1 / rank for rank in ranks if 0 < rank <= 10) / n
    metrics["avg_unique_papers_at_5"] = sum(unique) / n
    metrics["monopoly_at_5_rate"] = sum(monopoly) / n
    metrics["p50_latency_ms"] = median(latencies_ms) if latencies_ms else 0.0
    metrics["p95_latency_ms"] = (
        quantiles(latencies_ms, n=100, method="inclusive")[94]
        if len(latencies_ms) > 1
        else metrics["p50_latency_ms"]
    )
    return metrics


CONFIGS = {
    "bm25_only": {"mode": "bm25", "use_reranker": False},
    "dense_only": {"mode": "dense", "use_reranker": False},
    "hybrid_rrf": {"use_reranker": False},
    "hybrid_rrf_rerank": {},
    "hybrid_rrf_rerank_cap2": {"max_chunks_per_paper": 2},
    "hybrid_rrf_rerank_cap1": {"max_chunks_per_paper": 1},
    "hybrid_rrf_rerank_cap2_mmr": {"max_chunks_per_paper": 2, "mmr_lambda": 0.7},
}
SWEEP_COLUMNS = {
    "paper_recall_at_5": "Paper Recall@5",
    "evidence_recall_at_5": "Evidence Recall@5",
    "paper_mrr_at_10": "Paper MRR@10",
    "p50_latency_ms": "P50 (ms)",
    "p95_latency_ms": "P95 (ms)",
}
COLUMNS = {
    "paper_recall_at_5": "Paper Recall@5",
    "paper_recall_at_20": "Paper Recall@20",
    "paper_mrr_at_10": "Paper MRR@10",
    "evidence_recall_at_5": "Evidence Recall@5",
    "evidence_recall_at_20": "Evidence Recall@20",
    "evidence_mrr_at_10": "Evidence MRR@10",
    "avg_unique_papers_at_5": "Unique Papers@5",
    "monopoly_at_5_rate": "Monopoly@5 Rate",
    "p50_latency_ms": "P50 (ms)",
    "p95_latency_ms": "P95 (ms)",
}


def evaluate(
    retriever: HybridRetriever, examples: list[Example], mode: str, sweep: list[int]
) -> dict[str, Any]:
    queries = [example.query(mode) for example in examples]
    papers = [example.paper_id for example in examples]
    evidence = [example.gold_chunks for example in examples]

    def measure(top_k: int, candidate_k: int, **options: Any) -> dict[str, float]:
        rankings = []
        latencies = []
        for query in queries:
            start = perf_counter()
            hits = retriever.search(query, top_k=top_k, candidate_k=candidate_k, **options)
            latencies.append((perf_counter() - start) * 1000)
            rankings.append(hits)
        # A top-five miss can still contribute to MRR@10. Fetch only the missing
        # suffix, outside the timed sweep, keeping the original top five intact.
        if top_k == 5 and candidate_k > 5:
            for query, paper, hits in zip(queries, papers, rankings, strict=True):
                if len(hits) == 5 and all(hit.paper_id != paper for hit in hits):
                    extended = retriever.search(query, top_k=10, candidate_k=candidate_k, **options)
                    hits.extend(extended[5:])
        return compute_retrieval_metrics(rankings, papers, evidence, latencies)

    configs = {name: measure(20, 20, **options) for name, options in CONFIGS.items()}
    sweep_results = {}
    for k in sweep:
        metrics = measure(5, k)
        sweep_results[str(k)] = {key: metrics[key] for key in SWEEP_COLUMNS}
    return {"queries": len(queries), "configs": configs, "candidate_sweep": sweep_results}


def _table(label: str, rows: dict[str, dict[str, float]], columns: dict[str, str]) -> list[str]:
    lines = [
        "| " + " | ".join([label, *columns.values()]) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for name, metrics in rows.items():
        values = [f"{metrics[key]:.4f}" for key in columns]
        lines.append("| " + " | ".join([name, *values]) + " |")
    return lines


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# QASPER retrieval evaluation",
        "",
        f"Embedding: {report['embedding_backend']}. Reranker: {report['reranker_backend']}.",
        "Ablations use top_k=20 and candidate_k=20. MMR uses λ=0.7.",
        "The sweep times top_k=5 searches. Extra lookups for MRR@10 are outside the timer.",
    ]
    for mode, results in report["results"].items():
        lines.extend(["", f"## {mode} ({results['queries']} queries)", ""])
        lines.extend(_table("Configuration", results["configs"], COLUMNS))
        lines.extend(["", "### Candidate sweep", ""])
        lines.extend(_table("candidate_k", results["candidate_sweep"], SWEEP_COLUMNS))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--qasper-archive", type=Path)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--embedding-backend", choices=("tfidf", "bge-m3"), default="tfidf")
    parser.add_argument(
        "--reranker-backend", choices=("lexical", "bge-reranker"), default="lexical"
    )
    parser.add_argument("--query-mode", choices=("anchored", "question", "both"), default="both")
    parser.add_argument("--limit", type=int, default=300, help="Queries per mode (0 for all)")
    parser.add_argument("--candidate-sweep", default="10,20,40")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    try:
        sweep = [int(k) for k in args.candidate_sweep.split(",")]
    except ValueError:
        parser.error("--candidate-sweep requires comma-separated integers")
    if min(sweep) < 1:
        parser.error("--candidate-sweep values must be positive")
    if not (args.index_dir / "chroma.sqlite3").is_file():
        parser.error(f"Missing Chroma index in {args.index_dir}")
    try:
        archive = resolve_archive(args.qasper_archive, args.no_download)
        examples = load_examples(args.index_dir, archive)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    modes = ("anchored", "question") if args.query_mode == "both" else (args.query_mode,)
    report = {
        "index_dir": str(args.index_dir),
        "archive": str(archive),
        "embedding_backend": args.embedding_backend,
        "reranker_backend": args.reranker_backend,
        "limit": args.limit,
        "results": {},
    }
    # PersistentClient can write on open. Evaluate a private copy of the built index.
    with TemporaryDirectory() as temp:
        snapshot = shutil.copytree(args.index_dir, Path(temp) / "index")
        retriever = HybridRetriever(snapshot, args.embedding_backend, args.reranker_backend)
        for mode in modes:
            subset = [ex for ex in examples if mode == "question" or ex.search_query]
            if not subset:
                parser.error(f"No matching {mode} queries with indexed evidence in {archive}")
            report["results"][mode] = evaluate(retriever, subset[:args.limit or None], mode, sweep)
    markdown = markdown_report(report)
    print(markdown, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
