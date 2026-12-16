"""Parse open-access arXiv articles into section windows and intact tables."""

import io
import re
from html.parser import HTMLParser
from typing import Any

from pypdf import PdfReader

from scholartree.rag.chunker import _text_windows

_HEADINGS = {"h1", "h2", "h3", "h4"}
_IGNORED = {"nav", "script", "style", "footer", "noscript", "svg", "annotation"}
_TABLE_TAGS = {"tabular": "table", "tr": "tr", "th": "th", "td": "td"}


def _span(value: str | None) -> int:
    return min(int(value), 100) if value and re.fullmatch(r"[1-9]\d{0,2}", value) else 1


def _table_markdown(rows: list[list[tuple[str, int, int, bool]]]) -> str:
    # Fill a grid so a multi-column/row heading stays aligned with its values.
    grid: dict[tuple[int, int], str] = {}
    for y, row in enumerate(rows):
        x = 0
        for value, width, height, _ in row:
            while (y, x) in grid:
                x += 1
            for dy in range(min(height, len(rows) - y)):
                for dx in range(width):
                    grid[y + dy, x + dx] = value
            x += width
    if not grid:
        return ""
    width = max(x for _, x in grid) + 1
    cells = [[grid.get((y, x), "") for x in range(width)] for y in range(len(rows))]
    header_rows = 0
    for row in rows:
        if not row or not all(cell[3] for cell in row):
            break
        header_rows += 1
    header_rows = max(header_rows, 1)
    headers = [
        " / ".join(dict.fromkeys(value for value in col if value))
        for col in zip(*cells[:header_rows], strict=True)
    ]
    return "\n".join(
        "| " + " | ".join(value.replace("\\", "\\\\").replace("|", "\\|") for value in row) + " |"
        for row in [headers, ["---"] * width, *cells[header_rows:]]
    )


class ArticleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_article = False
        self.ignored: list[str] = []
        self.title = ""
        self.year: int | None = None
        self.section = "Article"
        self.blocks: list[dict[str, str]] = []
        self.paragraphs: list[str] = []
        self.capture = ""
        self.text: list[str] = []
        self.spans: list[str] = []
        self.table_depth = 0
        self.in_thead = False
        self.figure_depth = 0
        self.figure_tables: list[dict[str, str]] = []
        self.figure_caption = ""
        self.caption = ""
        self.rows: list[list[tuple[str, int, int, bool]]] = []
        self.cell_spans = (1, 1)

    def flush(self) -> None:
        if self.paragraphs:
            self.blocks.append(
                {
                    "section": self.section,
                    "chunk_type": "text",
                    "content": "\n\n".join(self.paragraphs),
                }
            )
            self.paragraphs.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        details = dict(attrs)
        if tag == "meta" and not self.in_article:
            content = details.get("content") or ""
            if details.get("name") == "citation_title":
                self.title = content.strip()
            if details.get("name") in {"citation_date", "citation_publication_date"}:
                year = re.match(r"\d{4}", content)
                if year:
                    self.year = int(year[0])
        if tag == "article":
            self.in_article = True
        if not self.in_article:
            if tag == "title":
                self.capture = tag
            return
        classes = (details.get("class") or "").split()
        original = tag
        if tag == "span":
            tag = next(
                (
                    _TABLE_TAGS[c[4:]]
                    for c in classes
                    if c[4:] in _TABLE_TAGS and c.startswith("ltx_")
                ),
                tag,
            )
            self.spans.append(tag)
        if tag in _IGNORED or "ltx_note" in classes or (self.ignored and tag == self.ignored[-1]):
            self.ignored.append(tag)
        if self.ignored:
            return
        if tag == "table":
            self.table_depth += 1
            if self.table_depth == 1:
                if self.capture == "p":
                    self.finish_capture()
                self.flush()
                self.rows = []
                self.caption = ""
        if self.table_depth > 1:
            if tag in {"td", "th", "br"} and self.capture:
                self.text.append(" ")
            return
        if self.table_depth:
            if tag == "thead":
                self.in_thead = True
            if tag == "tr":
                self.rows.append([])
            if tag in {"th", "td"}:
                spans = [details.get(key) for key in ("colspan", "rowspan")]
                if original == "span":
                    spans = [
                        next(
                            (
                                c.removeprefix(f"ltx_{key}_")
                                for c in classes
                                if c.startswith(f"ltx_{key}_")
                            ),
                            None,
                        )
                        for key in ("colspan", "rowspan")
                    ]
                self.cell_spans = (_span(spans[0]), _span(spans[1]))
            captures = {"th", "td", "caption"}
        else:
            if tag == "figure":
                if self.figure_depth == 0:
                    self.figure_caption = ""
                    self.figure_tables = []
                self.figure_depth += 1
            captures = _HEADINGS | {"p", "figcaption"}
        if tag in captures:
            if self.capture:
                self.finish_capture()
            self.capture = tag
        elif tag == "br" and self.capture:
            self.text.append(" ")

    def handle_data(self, data: str) -> None:
        if self.capture and not self.ignored:
            self.text.append(data)

    def finish_capture(self) -> None:
        tag, value = self.capture, " ".join("".join(self.text).split())
        self.text.clear()
        self.capture = ""
        if tag in {"td", "th"}:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append((value, *self.cell_spans, tag == "th" or self.in_thead))
        elif tag == "caption":
            self.caption = value
        elif tag == "figcaption" and self.figure_depth == 1:
            self.figure_caption = value
        elif tag == "title" and not self.title:
            self.title = value
        elif tag == "p" and value and not self.figure_depth:
            self.paragraphs.append(value)
        elif tag in _HEADINGS and value:
            self.flush()
            if tag == "h1" and not self.title:
                self.title = value
            self.section = value

    def handle_endtag(self, tag: str) -> None:
        if self.in_article and tag == "span" and self.spans:
            tag = self.spans.pop()
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
            return
        if tag == self.capture and self.table_depth <= 1:
            self.finish_capture()
        if tag == "thead":
            self.in_thead = False
        if tag == "table" and self.table_depth:
            self.table_depth -= 1
            if self.table_depth == 0 and (markdown := _table_markdown(self.rows)):
                block = {
                    "section": self.section,
                    "chunk_type": "table",
                    "content": f"{self.caption}\n\n{markdown}" if self.caption else markdown,
                }
                self.blocks.append(block)
                if self.figure_depth and not self.caption:
                    self.figure_tables.append(block)
        elif tag == "figure" and self.figure_depth:
            self.figure_depth -= 1
            if not self.figure_depth and self.figure_caption:
                for block in self.figure_tables:
                    block["content"] = f"{self.figure_caption}\n\n{block['content']}"
        elif tag == "article":
            self.flush()
            self.in_article = False


def html_chunks(html: str) -> list[dict[str, Any]]:
    parser = ArticleParser()
    parser.feed(html)
    parser.close()
    parser.flush()
    chunks = []
    section_index = table_index = 0
    for block in parser.blocks:
        metadata = {**block, "title": parser.title, "year": parser.year}
        if block["chunk_type"] == "table":
            table_index += 1
            chunks.append({**metadata, "chunk_suffix": f"table_{table_index}"})
        else:
            for content in _text_windows(block["content"], 1600, 180):
                section_index += 1
                chunks.append(
                    {**metadata, "content": content, "chunk_suffix": f"sec_{section_index}"}
                )
    return chunks


def pdf_chunks(pdf: bytes) -> list[dict[str, Any]]:
    reader = PdfReader(io.BytesIO(pdf))
    title = (reader.metadata.title or "").strip() if reader.metadata else ""
    return [
        {
            "chunk_suffix": f"p{page_number}_c{index}",
            "chunk_type": "text",
            "section": f"Page {page_number}",
            "content": content,
            "title": title,
            "page": page_number,
        }
        for page_number, page in enumerate(reader.pages, start=1)
        for index, content in enumerate(_text_windows(page.extract_text().strip(), 1600, 180), 1)
    ]
