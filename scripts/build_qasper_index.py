"""Build a ScholarTree index from the sample corpus or Allen AI QASPER."""

import argparse
import json
import re
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any

from scholartree.config import Settings
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import HybridRetriever

_QASPER_ARCHIVES = (
    (
        "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        {"qasper-train-v0.3.json", "qasper-dev-v0.3.json"},
    ),
    (
        "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        {"qasper-test-v0.3.json"},
    ),
)
_TABLE_LABEL = re.compile(r"^\s*(?:table|tab\.)(?:[\s:_-]|\d)", re.IGNORECASE)


def _records(value: list | dict | None) -> Iterable[dict[str, Any]]:
    """Accept both archive records and Datasets' column-oriented sequence layout."""
    if isinstance(value, dict):
        return (
            dict(zip(value, fields, strict=True)) for fields in zip(*value.values(), strict=True)
        )
    return value or []


def qasper_paper(record: dict[str, Any]) -> dict[str, Any]:
    """Adapt a QASPER paper to the shared chunker input."""
    sections = [
        {
            "heading": section.get("section_name") or "Full text",
            "text": "\n\n".join(section.get("paragraphs") or []),
        }
        for section in _records(record.get("full_text"))
    ]
    tables = []
    for asset in _records(record.get("figures_and_tables")):
        caption = (asset.get("caption") or "").strip()
        filename = asset.get("file") or ""
        body = asset.get("markdown") or asset.get("text") or ""
        if not (caption or filename or body):
            continue
        content = "\n\n".join(
            part for part in (body, f"Asset: {filename}" if filename else "") if part
        )
        if _TABLE_LABEL.match(caption) or _TABLE_LABEL.match(PurePosixPath(filename).stem):
            tables.append({"caption": caption or "Table", "markdown": content})
        else:
            sections.append(
                {
                    "heading": "Figure",
                    "text": "\n\n".join(part for part in (caption, content) if part),
                }
            )

    return {
        "paper_id": str(record["id"]),
        "title": record["title"],
        "year": record.get("year"),
        "abstract": record.get("abstract"),
        "sections": sections,
        "tables": tables,
    }


def load_qasper() -> Iterator[dict[str, Any]]:
    try:
        from datasets import DownloadManager
    except ImportError as exc:
        raise RuntimeError("QASPER indexing requires pip install 'scholartree[ml]'") from exc

    # Use the official data files through Datasets without executing the retired Hub loader.
    downloader = DownloadManager()
    for url, split_files in _QASPER_ARCHIVES:
        archive = downloader.download(url)
        found = set()
        for name, stream in downloader.iter_archive(archive):
            filename = PurePosixPath(name).name
            if filename in split_files:
                found.add(filename)
                for paper_id, record in json.load(stream).items():
                    yield qasper_paper({**record, "id": paper_id})
        if missing := split_files - found:
            raise ValueError(f"QASPER archive is missing {', '.join(sorted(missing))}")


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("sample", "qasper"), default="sample")
    parser.add_argument("--limit", type=int, help="Maximum number of papers to index")
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument(
        "--embedding-backend", choices=("bge-m3", "tfidf"), default=settings.embedding_backend
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    source = load_sample_papers() if args.source == "sample" else load_qasper()
    papers = list(islice(source, args.limit))
    chunks = [chunk for paper in papers for chunk in chunk_paper(paper)]
    retriever = HybridRetriever(args.index_dir, embedding_backend=args.embedding_backend)
    indexed = retriever.index_chunks(chunks)
    print(
        f"Indexed {indexed} chunks from {len(papers)} {args.source} papers in {retriever.index_dir}"
    )


if __name__ == "__main__":
    main()
