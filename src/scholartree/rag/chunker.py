"""Prepare narrative passages and intact benchmark tables for indexing."""

import json
import sysconfig
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str
    paper_id: str
    title: str
    year: int | None = None
    section: str
    chunk_type: Literal["text", "table"]
    content: str


def load_sample_papers(language: Literal["zh", "en"] = "en") -> list[dict[str, Any]]:
    name = "sample_papers_zh.json" if language == "zh" else "sample_papers.json"
    source = Path(__file__).resolve().parents[3] / "data" / name
    if not source.is_file():
        source = Path(sysconfig.get_path("data")) / "share/scholartree" / name
    with source.open(encoding="utf-8") as stream:
        return json.load(stream)


def _text_windows(text: str, max_chars: int, overlap: int) -> Iterator[str]:
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Keep the overlap usable even when the next whitespace is far away.
            boundary = max(start + overlap + 1, start + max_chars // 2)
            for position in range(end, boundary - 1, -1):
                if text[position].isspace():
                    end = position
                    break
        passage = text[start:end].strip()
        if passage:
            yield passage
        if end == len(text):
            break
        start = end - overlap


def chunk_paper(
    paper: dict[str, Any], max_chars: int = 1200, overlap: int = 150
) -> list[DocumentChunk]:
    """Chunk ordered sections (heading and text) and tables (caption and Markdown)."""
    if not 0 <= overlap < max_chars:
        raise ValueError("Require max_chars > 0 and 0 <= overlap < max_chars")
    metadata = {
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "year": paper.get("year"),
    }
    sections = list(paper.get("sections", []))
    if paper.get("abstract"):
        sections.insert(0, {"heading": "Abstract", "text": paper["abstract"]})
    chunks = [
        DocumentChunk(
            **metadata,
            chunk_id=f"{paper['paper_id']}::sec_{i}_chunk_{j}",
            section=section["heading"],
            chunk_type="text",
            content=passage,
        )
        for i, section in enumerate(sections, start=1)
        for j, passage in enumerate(
            _text_windows(section["text"].strip(), max_chars, overlap), start=1
        )
    ]
    for index, table in enumerate(paper.get("tables", []), start=1):
        caption = table.get("caption") or table.get("title") or f"Table {index}"
        chunks.append(
            DocumentChunk(
                **metadata,
                chunk_id=f"{paper['paper_id']}::table_{index}",
                section=caption,
                chunk_type="table",
                content=f"{caption}\n\n{table['markdown']}".rstrip(),
            )
        )
    return chunks
