"""Generate surveys and verify numbered citations against retrieved evidence."""

import re
from time import monotonic
from typing import Any, Literal

from pydantic import BaseModel, Field

from scholartree.models.het import HETTree

from .bottom_up_aggregator import postorder
from .het_controller import evidence_key, json_text
from .llm_client import AsyncLLMClient, Messages
from .research_trace import EventCallback, emit

_CITATION = re.compile(r"\[([0-9]+)\]")
_CITATION_PREFIX = re.compile(r"\[(?:citation|ref|cite):\s*([0-9]+)\]", re.I)
_CITATION_LINK = re.compile(r"(\[[0-9]+\])\([^\n)]*\)")
_REFERENCES = re.compile(
    r"^#{1,6}[^\S\n]+(?:\*\*)?(?:references\b|bibliography\b|参考文献|参考资料).*$",
    re.I | re.M,
)
_CHINESE_ABSTRACT = re.compile(
    r"^#{1,6}[^\S\n]+(?:摘要|执行摘要|\*\*(?:摘要|执行摘要)\*\*)[^\S\n]*$", re.M
)
_TRAILING_CITATIONS = re.compile(r"([。！？.!?])((?:[^\S\n]*\[[0-9]+\])+)")
_SENTENCE_BREAK = re.compile(
    r"(?<=[。！？])\s*|(?<=[.!?])\s+(?!\[\d+\])|(?<=[.!?])(?=[\u3400-\u9fff])"
    r"|(?<=\])\s+(?=[A-Z0-9])"
)


class CitationEntry(BaseModel):
    index: int
    evidence_id: str
    paper_id: str
    paper_title: str
    year: int | None
    source_chunk_id: str
    source_quote: str
    node_id: str
    node_path: list[str]
    supporting_chunks: list[dict[str, Any]] = Field(default_factory=list)


class SurveyReport(BaseModel):
    topic: str
    markdown: str
    citations: list[CitationEntry]
    reconciled_tables: dict[str, Any]
    metrics: dict[str, Any]
    tree: dict[str, Any]
    traceability_links: dict[str, CitationEntry] = Field(default_factory=dict)
    trace_events: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_papers: list[dict[str, Any]] = Field(default_factory=list)


def _citation_registry(tree: HETTree) -> tuple[list[CitationEntry], list[dict[str, Any]]]:
    citations: dict[str, CitationEntry] = {}
    evidence = []
    seen = set()
    for node_id in postorder(tree):
        node = tree.nodes[node_id]
        if node.status not in {"split", "leaf_confirmed"}:
            continue
        path = [node_id]
        while tree.nodes[path[-1]].parent_id is not None:
            parent_id = tree.nodes[path[-1]].parent_id
            assert parent_id is not None
            path.append(parent_id)
        path.reverse()
        for item in node.evidence_e:
            key = evidence_key(item)
            if key in seen:
                continue
            seen.add(key)
            citation = citations.get(item.paper_id)
            if citation is None:
                citation = CitationEntry(
                    index=len(citations) + 1,
                    evidence_id=item.evidence_id,
                    paper_id=item.paper_id,
                    paper_title=item.paper_title,
                    year=item.year,
                    source_chunk_id=item.source_chunk_id,
                    source_quote=item.source_quote,
                    node_id=node_id,
                    node_path=path,
                )
                citations[item.paper_id] = citation
            citation.supporting_chunks.append(
                {
                    "evidence_id": item.evidence_id,
                    "source_chunk_id": item.source_chunk_id,
                    "source_quote": item.source_quote,
                    "claim": item.claim,
                    "node_id": node_id,
                    "node_path": path,
                    "metric_table": item.metric_table,
                }
            )
            evidence.append(
                {
                    "index": citation.index,
                    "node_id": node_id,
                    "paper_id": item.paper_id,
                    "source_chunk_id": item.source_chunk_id,
                    "claim": item.claim,
                    "source_quote": item.source_quote,
                    "metric_table": item.metric_table,
                }
            )
    return list(citations.values()), evidence


def _substantive_sentences(body: str) -> list[str]:
    # A marker immediately after terminal punctuation cites the preceding sentence.
    body = _TRAILING_CITATIONS.sub(r"\2\1", body)
    sentences = []
    paragraph: list[str] = []
    in_code = False
    for line in [*body.splitlines(), ""]:
        line = line.strip()
        if line.startswith(("```", "~~~")):
            in_code = not in_code
            line = ""
        if in_code:
            continue
        if not line or line.startswith(("#", "|")):
            sentences.extend(_SENTENCE_BREAK.split(" ".join(paragraph)))
            paragraph.clear()
        elif re.match(r"^(?:[-*+] |\d+[.)] )", line):
            sentences.extend(_SENTENCE_BREAK.split(" ".join(paragraph)))
            paragraph = [re.sub(r"^(?:[-*+] |\d+[.)] )", "", line)]
        else:
            paragraph.append(line)
    return [sentence for sentence in sentences if re.search(r"\w", _CITATION.sub("", sentence))]


def verify_citations(
    markdown: str, citations: list[CitationEntry], *, language: Literal["zh", "en"] | None = None
) -> tuple[str, dict[str, Any]]:
    body = _CITATION_PREFIX.sub(
        r"[\1]", _CITATION_LINK.sub(r"\1", _REFERENCES.split(markdown, maxsplit=1)[0].strip())
    )
    valid = {str(entry.index) for entry in citations}
    markers = _CITATION.findall(body)
    sentences = _substantive_sentences(body)
    covered = sum(any(marker in valid for marker in _CITATION.findall(line)) for line in sentences)
    checked = _CITATION.sub(lambda match: match[0] if match[1] in valid else "", body)
    chinese = language == "zh" if language is not None else bool(_CHINESE_ABSTRACT.search(body))
    heading = "参考文献" if chinese else "References"
    chunk, node = ("切片", "节点") if chinese else ("chunk", "node")
    separator, period = ("，", "。") if chinese else (", ", ".")
    references = []
    for entry in citations:
        locations = dict.fromkeys(
            (support["source_chunk_id"], support["node_id"]) for support in entry.supporting_chunks
        ) or {(entry.source_chunk_id, entry.node_id): None}
        sources = separator.join(
            f"{chunk} `{chunk_id}` ({node} `{node_id}`)" for chunk_id, node_id in locations
        )
        title = " ".join(entry.paper_title.split())
        year = f" ({entry.year})" if entry.year is not None else ""
        references.append(
            f"- [{entry.index}] {title} — `{entry.paper_id}`{year}{separator}{sources}{period}"
        )
    return (
        checked.rstrip() + f"\n\n## {heading}\n\n" + "\n".join(references) + "\n",
        {
            "valid_citation_rate": sum(marker in valid for marker in markers) / len(markers)
            if markers
            else 0.0,
            "citation_coverage": covered / len(sentences) if sentences else 0.0,
            "citation_count": len(markers),
            "invalid_citation_count": sum(marker not in valid for marker in markers),
            "substantive_sentence_count": len(sentences),
        },
    )


async def write_traceable_survey(
    tree: HETTree,
    reconciled_tables: dict[str, Any],
    llm_client: AsyncLLMClient,
    *,
    history: Messages | None = None,
    language: Literal["zh", "en"] = "en",
    on_event: EventCallback | None = None,
    stream: bool = True,
) -> tuple[SurveyReport, int]:
    started = monotonic()
    emit(on_event, "writer_started", "writer", tree.root_id)
    citations, evidence = _citation_registry(tree)
    context = {
        "topic": tree.topic,
        "language": language,
        "sections": [
            {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "sub_topic": node.sub_topic,
                "summary_h": node.summary_h,
                "evidence_count": len(node.evidence_e),
                "paper_count": len({item.paper_id for item in node.evidence_e}),
            }
            for node in tree.nodes.values()
            if node.status in {"split", "leaf_confirmed"}
        ],
        "reconciled_tables": [
            {"benchmark": table["benchmark"], "rows": table["rows"]}
            for table in reconciled_tables.get("tables", [])
        ],
        "conflicts": reconciled_tables.get("conflicts", []),
        "evidence_registry": evidence,
    }
    language_name = "Chinese (中文)" if language == "zh" else "English"
    headings = (
        "## 摘要 | ## 1. 引言与研究背景 | ## 2. 核心研究方向与方法剖析 | "
        "## 3. 实验基准与综合对比 | ## 4. 局限性与未来研究方向"
        if language == "zh"
        else "## Abstract | ## 1. Introduction and Background | "
        "## 2. Core Research Directions and Methodologies | "
        "## 3. Experimental Benchmarks and Synthesis | "
        "## 4. Limitations and Future Directions"
    )
    instruction = (
        f"Traceable survey writer. Write a publication-style academic review in {language_name} "
        f"using these exact headings in order: {headings}. "
        "Use the user's exact research question as the H1 and scope every section to it. "
        "Write one concise abstract paragraph covering the problem, taxonomy, findings, and "
        "open challenges. In the introduction, establish the research background, define the "
        "scope, and explain how the review organizes the literature. Use objective academic "
        "prose throughout. Under section 2, organize ### subsections by technical theme. "
        "Let the number, length, and paragraph structure of subsections follow each theme's "
        "analytical importance and evidence density, using evidence_count and paper_count as "
        "signals. Give substantive, evidence-rich themes several paragraphs for synthesis and "
        "comparison. Keep lightly evidenced or narrow themes concise, and combine closely "
        "related small branches where they tell a coherent story. Discuss mechanisms, evolution, "
        "strengths, and trade-offs where the evidence supports them. "
        "In section 3, use quantitative Markdown comparison tables if outcomes are available, "
        "or a qualitative method comparison matrix for theoretical work. Use evaluation "
        "metrics relevant to the methods and tasks. Discuss token usage and API cost only for "
        "LLM cost or efficiency questions. Explain differences in evaluation protocols and "
        "distinguish observations from causal conclusions. In section 4, describe evidence gaps "
        "and concrete future evaluations. "
        "Place bare inline numeric markers such as [1] or [2] before sentence punctuation and "
        "in table source cells (never write literal [k] or [citation:1]). "
        "Cite each substantive claim and table row using only indices from evidence_registry. "
        "Evidence from the same paper shares one citation index. "
        "Keep paper and benchmark names, split boundaries, units, conflicts, and synthetic labels. "
        "Do not invent figures, sources, or citation IDs, even when prior messages contain raw "
        "observations. State evidence gaps explicitly. The localized references are appended "
        "from the registry, so leave that section out of the draft."
    )
    if history is None:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json_text(context)},
        ]
    else:
        messages = history
        messages.append({"role": "user", "content": instruction + "\n" + json_text(context)})
    complete = getattr(llm_client, "astream_complete", None)
    if stream and on_event is not None and complete is not None:
        response = await complete(
            messages,
            on_delta=lambda delta: on_event(
                {"type": "writer_chunk", "node_id": tree.root_id, "delta": delta}
            ),
        )
    else:
        response = await llm_client.acomplete(messages)
    if history is not None:
        history.append({"role": "assistant", "content": response.content})
    markdown, metrics = verify_citations(response.content, citations, language=language)
    emit(
        on_event,
        "writer_finished",
        "writer",
        tree.root_id,
        started=started,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        citation_count=metrics["citation_count"],
    )
    return (
        SurveyReport(
            topic=tree.topic,
            markdown=markdown,
            citations=citations,
            reconciled_tables=reconciled_tables,
            metrics=metrics,
            tree=tree.model_dump(mode="json"),
            traceability_links={str(entry.index): entry for entry in citations},
        ),
        response.total_tokens,
    )
