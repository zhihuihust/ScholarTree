"""ScholarTree's checkpointable LangGraph workflow."""

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, TypedDict
from uuid import uuid4

from filelock import AsyncFileLock
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import HETTree

from .bottom_up_aggregator import aggregate_tree
from .het_controller import HETController, TrajectoryRecorder, fallback_action
from .llm_client import AsyncLLMClient, UsageTrackingClient, use_client
from .research_trace import EventCallback, emit, merge_papers, node_finished, node_metadata
from .top_down_explorer import explore_frontier_step
from .traceable_writer import SurveyReport, write_traceable_survey


class ScholarTreeGraphState(TypedDict):
    topic: str
    tree_json: dict[str, Any]
    reconciled_tables: dict[str, Any]
    report_json: dict[str, Any]
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tool_calls: int
    step_count: int
    max_steps: int
    trace_events: list[dict[str, Any]]
    retrieved_papers: dict[str, dict[str, Any]]


def _add_usage(state: ScholarTreeGraphState, tracked: UsageTrackingClient) -> dict[str, int]:
    return {
        "total_tokens": state["total_tokens"] + tracked.usage["total_tokens"],
        "prompt_tokens": state["prompt_tokens"] + tracked.usage["prompt_tokens"],
        "completion_tokens": state["completion_tokens"] + tracked.usage["completion_tokens"],
    }


def build_scholartree_graph(
    llm_client: AsyncLLMClient,
    tool_bus: MCPToolBus,
    *,
    controller_llm_client: AsyncLLMClient | None = None,
    max_depth: int = 2,
    max_nodes: int = 12,
    max_tool_calls_per_node: int = 3,
    recorder: TrajectoryRecorder | None = None,
    language: Literal["zh", "en"] = "en",
    on_stage: Callable[[str], None] | None = None,
    on_event: EventCallback | None = None,
) -> StateGraph:
    tool_descriptions = None

    def stage(name: str) -> None:
        if on_stage is not None:
            on_stage(name)

    def record(events: list[dict[str, Any]], event: dict[str, Any]) -> None:
        if event["type"] != "writer_chunk":
            events.append(event)
        if on_event is not None:
            on_event(event)

    async def init_root(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("root")
        tree = HETTree.create_root(state["topic"])
        events: list[dict[str, Any]] = []
        emit(
            partial(record, events),
            "node_created",
            f"{tree.root_id}:created",
            tree.root_id,
            node=node_metadata(tree.nodes[tree.root_id]),
        )
        return {"tree_json": tree.model_dump(mode="json"), "trace_events": events}

    async def top_down_explore(state: ScholarTreeGraphState) -> dict[str, Any]:
        nonlocal tool_descriptions
        if tool_descriptions is None:
            stage("retrieve")
            tool_descriptions = await tool_bus.list_tools()
        tree = HETTree.model_validate(state["tree_json"])
        tracked = UsageTrackingClient(controller_llm_client or llm_client)
        controller = HETController(
            tracked,
            tool_descriptions,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_tool_calls_per_node=max_tool_calls_per_node,
            recorder=recorder,
            language=language,
        )
        events = state.get("trace_events", []).copy()
        papers = deepcopy(state.get("retrieved_papers", {}))
        tree, stats = await explore_frontier_step(
            tree,
            controller,
            tool_bus,
            on_event=partial(record, events),
            on_papers=partial(merge_papers, papers),
        )
        return {
            **_add_usage(state, tracked),
            "tree_json": tree.model_dump(mode="json"),
            "step_count": state["step_count"] + 1,
            "total_tool_calls": state["total_tool_calls"] + stats["total_tool_calls"],
            "trace_events": events,
            "retrieved_papers": papers,
        }

    def route(state: ScholarTreeGraphState) -> str:
        active = any(node["status"] == "exploring" for node in state["tree_json"]["nodes"].values())
        return (
            "top_down_explore"
            if active and state["step_count"] < state["max_steps"]
            else "bottom_up_aggregate"
        )

    async def bottom_up_aggregate(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("reconcile")
        tree = HETTree.model_validate(state["tree_json"])
        events = state.get("trace_events", []).copy()
        sink = partial(record, events)
        for node in tree.nodes.values():
            if node.status != "exploring":
                continue
            action = fallback_action(node, "The exploration step limit was reached.")
            if action.summary_h:
                tree.confirm_leaf(node.node_id, action.summary_h, action.extracted_evidence)
            else:
                tree.abort_node(node.node_id, action.abort_reason or action.reasoning)
            node_finished(sink, node, f"{node.node_id}:step_limit", action.reasoning)
        tracked = UsageTrackingClient(llm_client)
        tree, tables, _ = await aggregate_tree(
            tree, tracked, tool_bus, language=language, on_event=sink
        )
        reconciliations = sum(node.status == "split" for node in tree.nodes.values()) or 1
        return {
            **_add_usage(state, tracked),
            "tree_json": tree.model_dump(mode="json"),
            "reconciled_tables": tables,
            "total_tool_calls": state["total_tool_calls"] + reconciliations,
            "trace_events": events,
        }

    async def write_report(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("write")
        tracked = UsageTrackingClient(llm_client)
        events = state.get("trace_events", []).copy()
        report, _ = await write_traceable_survey(
            HETTree.model_validate(state["tree_json"]),
            state["reconciled_tables"],
            tracked,
            language=language,
            on_event=partial(record, events),
            stream=on_event is not None,
        )
        metrics = _add_usage(state, tracked)
        report.metrics.update(metrics, total_tool_calls=state["total_tool_calls"])
        report.trace_events = events
        report.retrieved_papers = list(state.get("retrieved_papers", {}).values())
        return {**metrics, "report_json": report.model_dump(mode="json"), "trace_events": events}

    graph = StateGraph(ScholarTreeGraphState)
    graph.add_node("init_root", init_root)
    graph.add_node("top_down_explore", top_down_explore)
    graph.add_node("bottom_up_aggregate", bottom_up_aggregate)
    graph.add_node("write_report", write_report)
    graph.add_edge(START, "init_root")
    graph.add_edge("init_root", "top_down_explore")
    graph.add_conditional_edges(
        "top_down_explore",
        route,
        {"top_down_explore": "top_down_explore", "bottom_up_aggregate": "bottom_up_aggregate"},
    )
    graph.add_edge("bottom_up_aggregate", "write_report")
    graph.add_edge("write_report", END)
    return graph


async def run_scholartree(
    topic: str,
    *,
    llm_client: AsyncLLMClient | None = None,
    controller_llm_client: AsyncLLMClient | None = None,
    tool_bus: MCPToolBus | None = None,
    checkpoint_db: str | None = None,
    thread_id: str | None = None,
    record_trajectories: bool = False,
    trajectory_log_path: str | Path | None = None,
    max_depth: int = 2,
    max_nodes: int = 12,
    max_tool_calls_per_node: int = 3,
    max_steps: int = 12,
    language: Literal["zh", "en"] = "en",
    on_stage: Callable[[str], None] | None = None,
    on_event: EventCallback | None = None,
) -> SurveyReport:
    topic = topic.strip()
    if not topic or max_steps < 1 or max_nodes < 1 or max_depth < 0 or max_tool_calls_per_node < 0:
        raise ValueError(
            "Supply a topic, positive max_steps/max_nodes, and non-negative depth/tool limits."
        )
    initial: ScholarTreeGraphState = {
        "topic": topic,
        "tree_json": {},
        "reconciled_tables": {},
        "report_json": {},
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tool_calls": 0,
        "step_count": 0,
        "max_steps": max_steps,
        "trace_events": [],
        "retrieved_papers": {},
    }
    async with use_client(llm_client) as client:
        recorder = None
        if record_trajectories:
            recorder = TrajectoryRecorder(trajectory_log_path or Settings().trajectory_log_path)
        graph = build_scholartree_graph(
            client,
            tool_bus or MCPToolBus(),
            controller_llm_client=controller_llm_client,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_tool_calls_per_node=max_tool_calls_per_node,
            recorder=recorder,
            language=language,
            on_stage=on_stage,
            on_event=on_event,
        )
        if checkpoint_db is None:
            state = await graph.compile().ainvoke(initial, {"recursion_limit": max_steps + 5})
        else:
            thread = thread_id or uuid4().hex
            lock = nullcontext()
            if checkpoint_db != ":memory:":
                database = Path(checkpoint_db).resolve()
                database.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256(thread.encode()).hexdigest()[:16]
                lock = AsyncFileLock(str(database) + f".{digest}.lock")
            async with lock, AsyncSqliteSaver.from_conn_string(checkpoint_db) as saver:
                app = graph.compile(checkpointer=saver)
                config = {
                    "configurable": {"thread_id": thread},
                    "recursion_limit": max_steps + 5,
                }
                snapshot = await app.aget_state(config)
                if snapshot.values:
                    if snapshot.values["topic"] != topic:
                        raise ValueError("This checkpoint thread belongs to a different topic.")
                    config["recursion_limit"] = snapshot.values["max_steps"] + 5
                    if snapshot.next:
                        state = await app.ainvoke(None, config, durability="sync")
                    else:
                        state = snapshot.values
                else:
                    state = await app.ainvoke(initial, config, durability="sync")
    return SurveyReport.model_validate(state["report_json"])
