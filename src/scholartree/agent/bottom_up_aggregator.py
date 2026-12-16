"""Reconcile and compress completed branches in post-order."""

from collections.abc import Iterator
from time import monotonic
from typing import Any, Literal

from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import EvidenceItem, HETTree

from .het_controller import evidence_key, json_text
from .llm_client import AsyncLLMClient
from .research_trace import EventCallback, emit


def postorder(tree: HETTree) -> Iterator[str]:
    stack = [(tree.root_id, False)]
    while stack:
        node_id, visited = stack.pop()
        if visited:
            yield node_id
        else:
            stack.append((node_id, True))
            stack.extend((child, False) for child in reversed(tree.nodes[node_id].children_ids))


async def reconcile_evidence(tool_bus: MCPToolBus, evidence: list[EvidenceItem]) -> dict[str, Any]:
    return await tool_bus.call_tool(
        "reconcile_benchmark_tables",
        {"evidence_list": [item.model_dump(mode="json") for item in evidence]},
    )


async def aggregate_tree(
    tree: HETTree,
    llm_client: AsyncLLMClient,
    tool_bus: MCPToolBus,
    *,
    language: Literal["zh", "en"] = "en",
    on_event: EventCallback | None = None,
) -> tuple[HETTree, dict[str, Any], int]:
    total = prompt = completion = 0
    node_usage = {}
    node_evidence_counts = {}
    started = monotonic()
    emit(on_event, "aggregate_started", "aggregate", tree.root_id)
    root_tables = {}
    for node_id in sorted(postorder(tree), key=lambda key: -tree.nodes[key].depth):
        parent = tree.nodes[node_id]
        if parent.status != "split":
            if node_id == tree.root_id:
                root_tables = await reconcile_evidence(tool_bus, parent.evidence_e)
            continue
        children = [tree.nodes[child_id] for child_id in parent.children_ids]
        evidence: dict[tuple[str, str, str], EvidenceItem] = {}
        for child in children:
            for item in child.evidence_e:
                evidence.setdefault(evidence_key(item), item)
        parent.evidence_e = list(evidence.values())
        node_evidence_counts[node_id] = len(parent.evidence_e)
        tables = await reconcile_evidence(tool_bus, parent.evidence_e)
        if node_id == tree.root_id:
            root_tables = tables
        context = {
            "sub_topic": parent.sub_topic,
            "children": [
                {"sub_topic": child.sub_topic, "summary_h": child.summary_h} for child in children
            ],
            "reconciled_tables": [
                {"benchmark": table["benchmark"], "rows": table["rows"]}
                for table in tables.get("tables", [])
            ],
            "conflicts": tables.get("conflicts", []),
        }
        response = await llm_client.acomplete(
            [
                {
                    "role": "system",
                    "content": (
                        "Bottom-up synthesis. Write one concise paragraph grounded in the "
                        "child summaries and reconciled tables. Preserve benchmark splits, "
                        "units, conflicts, and any synthetic provenance."
                        + (" Write the paragraph in Chinese." if language == "zh" else "")
                    ),
                },
                {"role": "user", "content": json_text(context)},
            ]
        )
        parent.summary_h = response.content.strip() or " ".join(
            child.summary_h for child in children
        )
        parent.token_usage += response.total_tokens
        node_usage[node_id] = parent.token_usage
        total += response.total_tokens
        prompt += response.prompt_tokens
        completion += response.completion_tokens
    emit(
        on_event,
        "aggregate_finished",
        "aggregate",
        tree.root_id,
        started=started,
        prompt_tokens=prompt,
        completion_tokens=completion,
        table_count=len(root_tables.get("tables", [])),
        conflict_count=len(root_tables.get("conflicts", [])),
        summary_h=tree.nodes[tree.root_id].summary_h,
        node_usage=node_usage,
        node_evidence_counts=node_evidence_counts,
    )
    return tree, root_tables, total
