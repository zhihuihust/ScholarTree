"""Research baseline that resends the complete tool-augmented message history."""

from typing import Any, Literal, TypedDict

from jsonschema.exceptions import ValidationError as SchemaError
from langgraph.graph import END, START, StateGraph

from scholartree.agent.bottom_up_aggregator import reconcile_evidence
from scholartree.agent.het_controller import (
    action_instructions,
    fallback_action,
    json_text,
    parse_json,
    tool_schemas,
    validate_action,
)
from scholartree.agent.llm_client import (
    JSON_OBJECT,
    AsyncLLMClient,
    Messages,
    UsageTrackingClient,
    use_client,
)
from scholartree.agent.research_trace import PaperCallback, summarize_papers
from scholartree.agent.top_down_explorer import execute_tool
from scholartree.agent.traceable_writer import write_traceable_survey
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import ControllerAction, HETNode, HETTree


class FlatState(TypedDict):
    topic: str
    messages: Messages
    observations: list[dict[str, Any]]
    final_action: dict[str, Any] | None
    turn: int
    metrics: dict[str, Any]
    result: dict[str, Any]


def _add_usage(metrics: dict[str, Any], tracked: UsageTrackingClient) -> dict[str, Any]:
    return {**metrics, **{key: metrics[key] + count for key, count in tracked.usage.items()}}


async def run_flat_baseline(
    topic: str,
    *,
    llm_client: AsyncLLMClient | None = None,
    tool_bus: MCPToolBus | None = None,
    max_turns: int = 8,
    language: Literal["zh", "en"] = "en",
    on_papers: PaperCallback | None = None,
) -> dict[str, Any]:
    topic = topic.strip()
    if not topic or max_turns < 1:
        raise ValueError("Supply a topic and positive max_turns.")
    bus = tool_bus or MCPToolBus()
    async with use_client(llm_client) as client:
        descriptions = await bus.list_tools()
        tools = tool_schemas(descriptions)

        async def research(state: FlatState) -> dict[str, Any]:
            messages = state["messages"].copy()
            tracked = UsageTrackingClient(client)
            response = await tracked.acomplete(messages, response_format=JSON_OBJECT)
            messages.append({"role": "assistant", "content": response.content})
            node = HETNode(
                node_id="N0",
                sub_topic=state["topic"],
                local_observations=state["observations"],
                tool_calls_count=state["metrics"]["total_tool_calls"],
            )
            turn = state["turn"] + 1
            metrics = _add_usage(state["metrics"], tracked)
            final_action = None
            try:
                action = validate_action(
                    parse_json(response.content),
                    node,
                    tools,
                    remaining_splits=0,
                    max_tool_calls=max_turns - 1,
                )
            except (ValueError, SchemaError) as error:
                detail = error.message if isinstance(error, SchemaError) else str(error)
                messages.append(
                    {"role": "user", "content": f"Return an allowed JSON action. {detail[:240]}"}
                )
            else:
                if action.action_type == "ToolCall":
                    result = await execute_tool(bus, action)
                    if on_papers is not None and action.tool_name is not None:
                        on_papers(summarize_papers(action.tool_name, result), None)
                    observation = {
                        "tool_name": action.tool_name,
                        "tool_args": action.tool_args,
                        "result": result,
                    }
                    node.local_observations.append(observation)
                    metrics["total_tool_calls"] += 1
                    messages.append(
                        {"role": "user", "content": "MCP observation:\n" + json_text(observation)}
                    )
                else:
                    final_action = action
            if turn >= max_turns - 1 and final_action is None:
                final_action = fallback_action(node, "The flat research turn limit was reached.")
            return {
                "messages": messages,
                "observations": node.local_observations,
                "turn": turn,
                "metrics": metrics,
                "final_action": final_action.model_dump(mode="json") if final_action else None,
            }

        def route(state: FlatState) -> str:
            return "write" if state["final_action"] is not None else "research"

        async def write(state: FlatState) -> dict[str, Any]:
            tree = HETTree.create_root(state["topic"])
            if state["final_action"] is not None:
                action = ControllerAction.model_validate(state["final_action"])
                if action.summary_h:
                    tree.confirm_leaf(tree.root_id, action.summary_h, action.extracted_evidence)
                else:
                    tree.abort_node(tree.root_id, action.abort_reason or action.reasoning)
            tables = await reconcile_evidence(bus, tree.nodes[tree.root_id].evidence_e)
            messages = state["messages"].copy()
            messages.append(
                {
                    "role": "user",
                    "content": "MCP reconciliation:\n" + json_text(tables),
                }
            )
            tracked = UsageTrackingClient(client)
            report, _ = await write_traceable_survey(
                tree, tables, tracked, history=messages, language=language
            )
            report.metrics.update(_add_usage(state["metrics"], tracked))
            report.metrics["total_tool_calls"] += 1
            result = report.model_dump(
                mode="json", exclude={"tree", "trace_events", "retrieved_papers"}
            )
            result["messages_count"] = len(messages)
            return {"result": result, "messages": messages}

        graph = StateGraph(FlatState)
        graph.add_node("research", research)
        graph.add_node("write", write)
        graph.add_edge(START, "research" if max_turns > 1 else "write")
        graph.add_conditional_edges("research", route, {"research": "research", "write": "write"})
        graph.add_edge("write", END)
        initial: FlatState = {
            "topic": topic,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Flat research agent. Use ToolCall or finish using ConfirmLeaf or Abort. "
                        "Read prior MCP observations as one continuous conversation.\n"
                        + action_instructions(descriptions, hierarchical=False)
                        + ("\nWrite claims and summaries in Chinese." if language == "zh" else "")
                    ),
                },
                {"role": "user", "content": json_text({"topic": topic})},
            ],
            "observations": [],
            "final_action": None,
            "turn": 0,
            "metrics": {
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tool_calls": 0,
            },
            "result": {},
        }
        state = await graph.compile().ainvoke(initial, {"recursion_limit": max_turns + 3})
        return state["result"]
