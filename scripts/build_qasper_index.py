"""Build a ScholarTree index from the sample corpus or Allen AI QASPER."""

import argparse
import json
import os
import re
import shutil
import tarfile
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import IO, Any
from urllib.parse import urlparse
from urllib.request import urlretrieve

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


def _download_qasper_archive(url: str) -> Path:
    cache_dir = Path(
        os.getenv("SCHOLARTREE_QASPER_CACHE", Path.home() / ".cache" / "scholartree" / "qasper")
    )
    archive = cache_dir / PurePosixPath(urlparse(url).path).name
    if archive.is_file():
        return archive

    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as stream:
        staged = Path(stream.name)
    try:
        urlretrieve(url, staged)
        staged.replace(archive)
    finally:
        staged.unlink(missing_ok=True)
    return archive


def _iter_qasper_archive(archive: Path) -> Iterator[tuple[str, IO[bytes]]]:
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            if member.isfile() and (split := stream.extractfile(member)) is not None:
                with split:
                    yield member.name, split


def load_qasper() -> Iterator[dict[str, Any]]:
    try:
        from datasets import DownloadManager
    except ImportError:
        download = _download_qasper_archive
        iter_archive = _iter_qasper_archive
    else:
        # Use the official data files without executing the retired Hub loader.
        manager = DownloadManager()
        download = manager.download
        iter_archive = manager.iter_archive

    for url, split_files in _QASPER_ARCHIVES:
        found = set()
        for name, stream in iter_archive(download(url)):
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
        "--clean", action="store_true", help="Remove existing index directory before indexing"
    )
    parser.add_argument(
        "--embedding-backend", choices=("bge-m3", "tfidf"), default=settings.embedding_backend
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    papers = list(
        islice(load_sample_papers() if args.source == "sample" else load_qasper(), args.limit)
    )
    chunks = [chunk for paper in papers for chunk in chunk_paper(paper)]
    if args.clean and args.index_dir.exists():
        shutil.rmtree(args.index_dir)
    retriever = HybridRetriever(args.index_dir, embedding_backend=args.embedding_backend)
    indexed = retriever.index_chunks(chunks)
    print(
        f"Indexed {indexed} chunks from {len(papers)} {args.source} papers in {retriever.index_dir}"
    )


if __name__ == "__main__":
    main()
