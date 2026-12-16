"""Explore the active tree frontier with bounded sibling concurrency."""

import asyncio
from time import monotonic
from typing import Any
from uuid import uuid4

from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import ControllerAction, HETTree

from .het_controller import HETController
from .research_trace import (
    EventCallback,
    PaperCallback,
    emit,
    node_finished,
    node_metadata,
    summarize_papers,
    tool_result_counts,
)


async def execute_tool(tool_bus: MCPToolBus, action: ControllerAction) -> Any:
    assert action.tool_name is not None
    try:
        return await tool_bus.call_tool(action.tool_name, action.tool_args)
    except Exception as error:
        # Keep failed requests in the budget and let the next action recover or finish.
        return {"error": type(error).__name__, "tool_name": action.tool_name}


async def explore_frontier_step(
    tree: HETTree,
    controller: HETController,
    tool_bus: MCPToolBus,
    max_concurrency: int = 4,
    *,
    on_event: EventCallback | None = None,
    on_papers: PaperCallback | None = None,
) -> tuple[HETTree, dict[str, int]]:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive.")
    frontier = [node.node_id for node in tree.nodes.values() if node.status == "exploring"]
    semaphore = asyncio.Semaphore(max_concurrency)
    snapshot = tree.model_copy(deep=True)
    loop = asyncio.get_running_loop()
    decisions: dict[str, asyncio.Future[tuple[ControllerAction, int, str, dict[str, Any]]]] = {
        node_id: loop.create_future() for node_id in frontier
    }
    stats = {"total_tokens": 0, "total_tool_calls": 0}

    async def explore(node_id: str) -> None:
        async with semaphore:
            started = monotonic()
            step_id = uuid4().hex
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
            action, tokens = await controller.decide(snapshot, node_id, usage=usage)
            metrics = {"started": started, **usage}
            decisions[node_id].set_result((action, tokens, step_id, metrics))
            if action.action_type != "ToolCall":
                return
            assert action.tool_name is not None
            payload = {
                "tool_name": action.tool_name,
                "tool_args": action.tool_args,
                "reasoning": action.reasoning,
            }
            emit(on_event, "tool_started", step_id, node_id, **payload)
            result = await execute_tool(tool_bus, action)
            tree.record_observation(node_id, action.tool_name, action.tool_args, result)
            stats["total_tool_calls"] += 1
            if on_event is not None or on_papers is not None:
                papers = summarize_papers(action.tool_name, result)
                if on_papers is not None:
                    on_papers(papers, node_id)
                hits_count, error = tool_result_counts(result)
                emit(
                    on_event,
                    "tool_finished",
                    step_id,
                    node_id,
                    hits_count=hits_count,
                    papers=papers[:8],
                    error=error,
                    **payload,
                    **metrics,
                )

    async def apply_decisions() -> None:
        # Allocate shared split slots in frontier order as decisions arrive.
        for node_id, decision in decisions.items():
            action, tokens, step_id, metrics = await decision
            node = tree.nodes[node_id]
            node.token_usage += tokens
            stats["total_tokens"] += tokens
            if action.action_type == "ToolCall":
                continue
            if action.action_type == "SplitSubTopics":
                remaining = controller.split_slots(tree, node)
                if remaining < 2:
                    # A sibling filled the tree. Revisit this node with leaf actions.
                    continue
                children = tree.split_node(
                    node_id,
                    action.sub_topics[:remaining],
                    scopes=action.sub_topic_scopes[:remaining] if action.sub_topic_scopes else None,
                )
                node.summary_h = action.summary_h or ""
                emit(
                    on_event,
                    "node_split",
                    step_id,
                    node_id,
                    children=[node_metadata(child) for child in children],
                    reasoning=action.reasoning,
                    **metrics,
                )
                for child in children:
                    emit(
                        on_event,
                        "node_created",
                        f"{child.node_id}:created",
                        child.node_id,
                        node=node_metadata(child),
                    )
                continue
            if action.action_type == "ConfirmLeaf":
                assert action.summary_h is not None
                tree.confirm_leaf(node_id, action.summary_h, action.extracted_evidence)
            else:
                assert action.abort_reason is not None
                tree.abort_node(node_id, action.abort_reason)
            node_finished(on_event, node, step_id, action.reasoning, **metrics)

    tasks = [asyncio.create_task(explore(node_id)) for node_id in frontier]
    tasks.append(asyncio.create_task(apply_decisions()))
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return tree, stats
