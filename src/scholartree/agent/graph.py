"""ScholarTree's checkpointable LangGraph workflow."""

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import monotonic
from typing import Any, Literal, TypedDict
from uuid import uuid4

from filelock import AsyncFileLock
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import HETTree

from .bottom_up_aggregator import aggregate_tree
from .het_controller import HETController, TrajectoryRecorder, _top_branch_id, fallback_action
from .llm_client import AsyncLLMClient, UsageTrackingClient, use_client
from .research_trace import EventCallback, emit, merge_papers, node_finished, node_metadata
from .top_down_explorer import explore_frontier_step
from .traceable_writer import (
    SurveyReport,
    critique_survey_report,
    evaluate_report_quality,
    is_revision_regression,
    write_traceable_survey,
)


class ScholarTreeGraphState(TypedDict):
    """贯穿整张 LangGraph 状态机的共享“行李箱”（每个节点读取它，并只返回自己更新的字段）。"""

    topic: str  # 用户输入的研究问题
    tree_json: dict[str, Any]  # 整棵分层证据树（HETTree）序列化后的 JSON
    reconciled_tables: dict[str, Any]  # 自底向上跨论文对齐后的实验指标表格
    report_json: dict[str, Any]  # 最终生成的综述报告（SurveyReport）序列化 JSON
    total_tokens: int  # 累计总 Token 消耗
    prompt_tokens: int  # 累计输入 Token
    completion_tokens: int  # 累计输出 Token
    total_tool_calls: int  # 累计 MCP 工具调用次数
    step_count: int  # 自顶向下探索已经跑了多少轮（每轮并发推进一步前沿节点）
    max_steps: int  # 最大探索轮数上限，防止模型死循环
    trace_events: list[dict[str, Any]]  # 发给前端展示树生长/飞线/时间线的事件记录
    retrieved_papers: dict[str, dict[str, Any]]  # 按 paper_id 去重保存的所有召回论文
    blackboard: dict[str, Any]  # 全局索引反思记录（重试提示、重叠警告、重新开放的节点）
    backtrack_count: int  # 证据树审计与报告评审共用的回溯轮数
    revision_count: int  # 外循环已安排的报告修订次数
    revision_feedback: list[str]  # 质量门禁发现的待修订问题


def _add_usage(state: ScholarTreeGraphState, tracked: UsageTrackingClient) -> dict[str, int]:
    """把当前这一步刚花掉的 Token 累加到全局状态里。"""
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
    enable_blackboard: bool | None = None,
    max_backtracks: int = 1,
    max_revisions: int = 1,
    enable_llm_critic: bool = False,
) -> StateGraph:
    """组装 ScholarTree 的六节点三循环状态图（这里只定义“站点”和“连线”，还没有运行）。"""
    # 缓存 MCP 工具清单，只在第一轮探索时向 tool_bus 查询一次
    tool_descriptions = None
    # 通用模型默认使用轻量全局索引，微调控制器默认保持原有训练提示词
    use_blackboard = (
        (controller_llm_client is None) if enable_blackboard is None else enable_blackboard
    )

    def stage(name: str) -> None:
        # 通知外部（如 Web 前端进度条）当前进入哪个大阶段：root/retrieve/reconcile/write
        if on_stage is not None:
            on_stage(name)

    def record(
        events: list[dict[str, Any]], event: dict[str, Any], *, suffix: str = ""
    ) -> None:
        # 记录轨迹事件供回放（跳过逐字流式碎片 writer_chunk，避免事件数组过大）
        if event["type"] != "writer_chunk":
            if suffix:
                event["step_id"] += suffix
            events.append(event)
        if on_event is not None:
            on_event(event)

    def copy_blackboard(state: ScholarTreeGraphState) -> dict[str, list[str]]:
        return {
            key: list(state.get("blackboard", {}).get(key, []))
            for key in ("notes", "overlap_warnings", "reopened_nodes")
        }

    # ---------- 第 1 站：初始化根节点 N0 ----------
    async def init_root(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("root")
        # 创建只有 1 个根节点（N0，depth=0，status="exploring"）的初始证据树
        tree = HETTree.create_root(state["topic"])
        events: list[dict[str, Any]] = []
        # 推送 node_created 事件，前端画布立刻画出根节点 N0
        emit(
            partial(record, events),
            "node_created",
            f"{tree.root_id}:created",
            tree.root_id,
            node=node_metadata(tree.nodes[tree.root_id]),
        )
        # LangGraph 会自动把返回的字典合并进全局 state（只覆盖这里给出的 key）
        return {"tree_json": tree.model_dump(mode="json"), "trace_events": events}

    # ---------- 第 2 站：自顶向下探索一轮（内循环，可借助全局索引） ----------
    async def top_down_explore(state: ScholarTreeGraphState) -> dict[str, Any]:
        nonlocal tool_descriptions
        if tool_descriptions is None:
            stage("retrieve")
            # 拉取 5 个 MCP 工具的名称、描述和 JSON Schema 入参说明
            tool_descriptions = await tool_bus.list_tools()
        # 把 state 里的 JSON 还原成带校验的 HETTree 对象
        tree = HETTree.model_validate(state["tree_json"])
        # 支持双模型路由：如果传了微调的 8B 控制器（controller_llm_client），探索阶段优先用它
        tracked = UsageTrackingClient(controller_llm_client or llm_client)
        controller = HETController(
            tracked,
            tool_descriptions,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_tool_calls_per_node=max_tool_calls_per_node,
            recorder=recorder,
            language=language,
            enable_blackboard=use_blackboard,
            blackboard_notes=state.get("blackboard", {}).get("notes", []),
        )
        events = state.get("trace_events", []).copy()
        papers = deepcopy(state.get("retrieved_papers", {}))
        # 对当前所有 status=="exploring" 的前沿节点并发推进 1 步（拆分支/调工具/确认叶子/终止）
        tree, stats = await explore_frontier_step(
            tree,
            controller,
            tool_bus,
            on_event=partial(record, events),
            on_papers=partial(merge_papers, papers),
        )
        # 返回更新后的树、轮数 +1、Token 与工具调用累加值，供下一轮或下一站使用
        return {
            **_add_usage(state, tracked),
            "tree_json": tree.model_dump(mode="json"),
            "step_count": state["step_count"] + 1,
            "total_tool_calls": state["total_tool_calls"] + stats["total_tool_calls"],
            "trace_events": events,
            "retrieved_papers": papers,
        }

    # ---------- 内循环条件路由器（红绿灯）：决定继续探索还是进入反思 ----------
    def route_after_explore(state: ScholarTreeGraphState) -> str:
        # 检查树里是否还有处于“探索中”的节点
        active = any(node["status"] == "exploring" for node in state["tree_json"]["nodes"].values())
        return (
            "top_down_explore"
            if active and state["step_count"] < state["max_steps"]
            else "reflect_tree"
        )

    # ---------- 第 3 站：确定性证据树审计（中循环，有限次回溯） ----------
    async def reflect_tree(state: ScholarTreeGraphState) -> dict[str, Any]:
        tree = HETTree.model_validate(state["tree_json"])
        events = state.get("trace_events", []).copy()
        blackboard = copy_blackboard(state)
        # 审计一：只比较不同一级分支的已确认叶节点，按论文 ID 计算 Jaccard 重叠率。
        leaves = [
            node for node in tree.nodes.values()
            if node.status == "leaf_confirmed" and node.evidence_e
        ]
        new_overlaps = []
        for a, b in combinations(leaves, 2):
            if _top_branch_id(tree, a.node_id) == _top_branch_id(tree, b.node_id):
                continue
            papers_a = {item.paper_id for item in a.evidence_e}
            papers_b = {item.paper_id for item in b.evidence_e}
            union, inter = papers_a | papers_b, papers_a & papers_b
            if not union or len(inter) / len(union) <= 0.5:
                continue
            warning = (
                f"Cross-branch paper overlap: {a.node_id} and {b.node_id} "
                f"({len(inter) / len(union):.0%})."
            )
            if warning not in blackboard["overlap_warnings"]:
                blackboard["overlap_warnings"].append(warning)
                new_overlaps.append(warning)
            # 保留论文覆盖面更大的叶节点，仅在另一叶节点仍有独有证据时剪除重复论文。
            secondary = b if len(papers_a) >= len(papers_b) else a
            unique = [item for item in secondary.evidence_e if item.paper_id not in inter]
            if unique:
                secondary.evidence_e = unique

        # 审计二：前沿自然收敛且探索与回溯预算尚有余额时，重试完全缺乏证据的一级分支。
        reopened = []
        backtrack_count = state.get("backtrack_count", 0)
        if (
            not any(node.status == "exploring" for node in tree.nodes.values())
            and backtrack_count < max_backtracks
            and state["step_count"] < state["max_steps"]
        ):
            root = tree.nodes[tree.root_id]
            branches = root.children_ids if root.status == "split" else [tree.root_id]
            for branch_id in branches:
                branch_nodes = [
                    node for node in tree.nodes.values()
                    if _top_branch_id(tree, node.node_id) == branch_id
                ]
                if any(node.evidence_e for node in branch_nodes):
                    continue
                candidate = min(
                    (
                        node for node in branch_nodes
                        if node.status in {"aborted", "leaf_confirmed"} and not node.children_ids
                    ),
                    key=lambda node: node.depth,
                    default=None,
                )
                if candidate is None:
                    continue
                nid = candidate.node_id
                tree.reopen_node(nid)
                reopened.append(nid)
                blackboard["reopened_nodes"].append(nid)
                blackboard["notes"].append(
                    f"Backtrack retry for {nid} ({candidate.sub_topic[:50]}): prior attempt "
                    "yielded 0 citable evidence; broaden query terms or try another search tool."
                )
                if len(reopened) == 2:
                    break
        if reopened:
            backtrack_count += 1
        # 健康的证据树直接通过；只有回溯或新增重叠警告时才记录审计事件（无 LLM/MCP 调用）。
        if reopened or new_overlaps:
            emit(
                partial(record, events),
                "tree_reflected",
                f"reflect:{state['step_count']}",
                tree.root_id,
                action="backtrack" if reopened else "dedup",
                reopened=reopened,
                overlap_count=len(new_overlaps),
            )
        return {
            "tree_json": tree.model_dump(mode="json"),
            "blackboard": blackboard,
            "backtrack_count": backtrack_count,
            "trace_events": events,
        }

    def route_after_reflect(state: ScholarTreeGraphState) -> str:
        # 仅有重新开放的前沿节点且仍有步数预算时，回到内循环继续探索。
        active = any(node["status"] == "exploring" for node in state["tree_json"]["nodes"].values())
        return (
            "top_down_explore"
            if active and state["step_count"] < state["max_steps"]
            else "bottom_up_aggregate"
        )

    # ---------- 第 4 站：自底向上汇总与跨论文表格对齐 ----------
    async def bottom_up_aggregate(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("reconcile")
        tree = HETTree.model_validate(state["tree_json"])
        events = state.get("trace_events", []).copy()
        suffix = f":{state['backtrack_count']}" if state.get("report_json") else ""
        sink = partial(record, events, suffix=suffix)
        # 兜底收尾：如果是因为达到 max_steps 跳出循环，把残余的 exploring 节点强制确认或终止
        for node in tree.nodes.values():
            if node.status != "exploring":
                continue
            action = fallback_action(node, "The exploration step limit was reached.")
            if action.summary_h:
                tree.confirm_leaf(node.node_id, action.summary_h, action.extracted_evidence)
            else:
                tree.abort_node(node.node_id, action.abort_reason or action.reasoning)
            node_finished(sink, node, f"{node.node_id}:step_limit", action.reasoning)
        # 后序遍历整棵树：从最底层叶子向上合并证据、调用 MCP 对齐实验表、逐层压缩父节点摘要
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

    # ---------- 第 5 站：撰写可溯源学术综述（外循环中也支持针对性修订） ----------
    async def write_report(state: ScholarTreeGraphState) -> dict[str, Any]:
        stage("write")
        tracked = UsageTrackingClient(llm_client)
        events = state.get("trace_events", []).copy()
        tree = HETTree.model_validate(state["tree_json"])
        is_revision = bool(state.get("revision_feedback") and state.get("report_json"))
        previous = SurveyReport.model_validate(state["report_json"]) if is_revision else None
        suffix = ""
        if state.get("report_json"):
            suffix = f":{state.get('backtrack_count', 0)}:{state.get('revision_count', 0)}"
        # 基于汇总后的整棵树和对齐表写综述（大树自动两阶段分章流式写作 + 校验与顺序重排引文）
        report, _ = await write_traceable_survey(
            tree,
            state["reconciled_tables"],
            tracked,
            language=language,
            on_event=partial(record, events, suffix=suffix),
            stream=on_event is not None,
            revision_feedback=state.get("revision_feedback") or None,
            previous_markdown=previous.markdown if previous else None,
        )
        if previous and is_revision_regression(previous, report, tree, state["reconciled_tables"]):
            report = previous
        metrics = _add_usage(state, tracked)
        report.metrics.update(metrics, total_tool_calls=state["total_tool_calls"])
        report.trace_events = events
        report.retrieved_papers = list(state.get("retrieved_papers", {}).values())
        return {
            **metrics,
            "report_json": report.model_dump(mode="json"),
            "trace_events": events,
            "revision_feedback": [],
        }

    # ---------- 第 6 站：先检查确定性规则，再按预算评审报告 ----------
    async def verify_report(state: ScholarTreeGraphState) -> dict[str, Any]:
        report = SurveyReport.model_validate(state["report_json"])
        tree = HETTree.model_validate(state["tree_json"])
        issues = evaluate_report_quality(report, tree, state["reconciled_tables"])
        events = state.get("trace_events", []).copy()
        revision_count = state.get("revision_count", 0)
        backtrack_count = state.get("backtrack_count", 0)
        can_revise = revision_count < max_revisions
        can_backtrack = (
            backtrack_count < max_backtracks and state["step_count"] < state["max_steps"]
        )
        step_id = f"verify:{backtrack_count}:{revision_count}"
        sink = partial(record, events)
        updates: dict[str, Any] = {"revision_feedback": [], "trace_events": events}
        if issues:
            if can_revise:
                emit(
                    sink, "report_verified", step_id, tree.root_id,
                    source="rules", action="revise", issues=issues, revision=revision_count + 1,
                )
                return {
                    "revision_feedback": issues,
                    "revision_count": revision_count + 1,
                    "trace_events": events,
                }
            emit(
                sink, "report_verified", step_id, tree.root_id,
                source="rules", action="max_revisions_reached", issues=issues,
            )
        elif enable_llm_critic and (can_revise or can_backtrack):
            tracked = UsageTrackingClient(llm_client)
            started = monotonic()
            critique = await critique_survey_report(
                report, tree, state["reconciled_tables"], tracked,
                language=language, allow_backtrack=can_backtrack, allow_revision=can_revise,
            )
            usage = _add_usage(state, tracked)
            updates.update(usage)
            report.metrics.update(usage)
            decision: dict[str, Any] = {"action": "pass", "issues": []}
            if critique.verdict == "backtrack_tree" and can_backtrack and critique.weak_node_ids:
                blackboard = copy_blackboard(state)
                reopened = critique.weak_node_ids[:2]
                hint = " ".join(critique.issues)[:200] or "Retrieve missing core evidence."
                if critique.suggested_queries:
                    hint += f"; try queries: {', '.join(critique.suggested_queries[:2])}"
                for nid in reopened:
                    node = tree.reopen_node(nid)
                    blackboard["reopened_nodes"].append(nid)
                    blackboard["notes"].append(
                        f"Critic backtrack for {nid} ({node.sub_topic[:50]}): {hint}"
                    )
                updates.update(
                    tree_json=tree.model_dump(mode="json"),
                    blackboard=blackboard,
                    backtrack_count=backtrack_count + 1,
                )
                decision.update(
                    action="backtrack", issues=critique.issues, reopened=reopened,
                    suggested_queries=critique.suggested_queries,
                )
            elif critique.verdict == "revise_writing" and can_revise and critique.issues:
                next_rev = revision_count + 1
                updates.update(revision_feedback=critique.issues, revision_count=next_rev)
                decision.update(action="revise", issues=critique.issues, revision=next_rev)
            emit(
                sink, "report_verified", step_id, tree.root_id,
                started=started,
                prompt_tokens=tracked.usage["prompt_tokens"],
                completion_tokens=tracked.usage["completion_tokens"],
                source="llm_critic",
                **decision,
            )
            if decision["action"] == "backtrack":
                stage("retrieve")
        report.trace_events = events
        return {**updates, "report_json": report.model_dump(mode="json")}

    def route_after_verify(state: ScholarTreeGraphState) -> str:
        active = any(node["status"] == "exploring" for node in state["tree_json"]["nodes"].values())
        if active and state["step_count"] < state["max_steps"]:
            return "top_down_explore"
        return "write_report" if state.get("revision_feedback") else END

    # ---------- 正式用 LangGraph 把 6 个站点连成一张有向循环图 ----------
    # 1. 创建状态图，并声明这张图传递的数据结构是 ScholarTreeGraphState
    graph = StateGraph(ScholarTreeGraphState)
    # 2. 注册 6 个节点（名字 -> 上面对应的异步处理函数）
    graph.add_node("init_root", init_root)
    graph.add_node("top_down_explore", top_down_explore)
    graph.add_node("reflect_tree", reflect_tree)
    graph.add_node("bottom_up_aggregate", bottom_up_aggregate)
    graph.add_node("write_report", write_report)
    graph.add_node("verify_report", verify_report)
    # 3. 连接固定边：START -> init_root -> top_down_explore
    graph.add_edge(START, "init_root")
    graph.add_edge("init_root", "top_down_explore")
    # 4. 内循环：前沿尚未收敛时继续探索，收敛或达到步数上限时进入反思
    graph.add_conditional_edges(
        "top_down_explore",
        route_after_explore,
        {"top_down_explore": "top_down_explore", "reflect_tree": "reflect_tree"},
    )
    # 5. 中循环：反思发现空分支且预算允许时回溯，否则进入自底向上汇总
    graph.add_conditional_edges(
        "reflect_tree",
        route_after_reflect,
        {"top_down_explore": "top_down_explore", "bottom_up_aggregate": "bottom_up_aggregate"},
    )
    # 6. 报告评审后补充检索、修订或结束运行
    graph.add_edge("bottom_up_aggregate", "write_report")
    graph.add_edge("write_report", "verify_report")
    graph.add_conditional_edges(
        "verify_report",
        route_after_verify,
        {"top_down_explore": "top_down_explore", "write_report": "write_report", END: END},
    )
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
    enable_blackboard: bool | None = None,
    max_backtracks: int = 1,
    max_revisions: int = 1,
    enable_llm_critic: bool = False,
) -> SurveyReport:
    """整个 ScholarTree 的总执行入口：装好初始状态 -> 建图 -> 编译并启动运行 -> 返回最终报告。"""
    topic = topic.strip()
    if not topic or max_steps < 1 or max_nodes < 1 or max_depth < 0 or max_tool_calls_per_node < 0:
        raise ValueError(
            "Supply a topic, positive max_steps/max_nodes, and non-negative depth/tool limits."
        )
    if max_backtracks < 0 or max_revisions < 0:
        raise ValueError("max_backtracks and max_revisions must be non-negative.")
    # 准备第 0 步的空“行李箱” state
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
        "blackboard": {"notes": [], "overlap_warnings": [], "reopened_nodes": []},
        "backtrack_count": 0,
        "revision_count": 0,
        "revision_feedback": [],
    }
    async with use_client(llm_client) as client:
        recorder = None
        if record_trajectories:
            recorder = TrajectoryRecorder(trajectory_log_path or Settings().trajectory_log_path)
        # 调用上面的函数，先把状态图搭起来（此时只是“设计图纸”）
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
            enable_blackboard=enable_blackboard,
            max_backtracks=max_backtracks,
            max_revisions=max_revisions,
            enable_llm_critic=enable_llm_critic,
        )
        # 默认留出 12 步供固定节点和两层回环使用；自定义更大回溯/修订上限时相应增加余量。
        recursion_overhead = max(12, 6 + 4 * max_backtracks + 2 * max_revisions)
        if checkpoint_db is None:
            # 无断点存档模式：compile() 把图纸编译成可执行应用，ainvoke() 塞进初始 state 跑完
            # recursion_limit 默认设为 max_steps + 12，涵盖反思、门禁及额外修订等节点步数
            state = await graph.compile().ainvoke(
                initial, {"recursion_limit": max_steps + recursion_overhead}
            )
        else:
            # 带 SQLite 断点续跑模式：每跑完一个节点自动存盘，中途中断后传相同 thread_id 可续跑
            thread = thread_id or uuid4().hex
            lock = nullcontext()
            if checkpoint_db != ":memory:":
                database = Path(checkpoint_db).resolve()
                database.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256(thread.encode()).hexdigest()[:16]
                # 针对同一 thread_id 加文件锁，防止两个进程同时续跑写坏存档
                lock = AsyncFileLock(str(database) + f".{digest}.lock")
            async with lock, AsyncSqliteSaver.from_conn_string(checkpoint_db) as saver:
                app = graph.compile(checkpointer=saver)
                config = {
                    "configurable": {"thread_id": thread},
                    "recursion_limit": max_steps + recursion_overhead,
                }
                # 查一下 SQLite 里这个 thread_id 有没有上次没跑完的存档
                snapshot = await app.aget_state(config)
                if snapshot.values:
                    if snapshot.values["topic"] != topic:
                        raise ValueError("This checkpoint thread belongs to a different topic.")
                    config["recursion_limit"] = snapshot.values["max_steps"] + recursion_overhead
                    if snapshot.next:
                        # 还有未执行的下一站：传 None 让 LangGraph 直接从上次中断的站点续跑
                        state = await app.ainvoke(None, config, durability="sync")
                    else:
                        # 之前已经跑完了：直接复用存档结果，不重跑
                        state = snapshot.values
                else:
                    # 首次运行：把 initial 塞进去从头开始，并每步同步落盘（durability="sync"）
                    state = await app.ainvoke(initial, config, durability="sync")
    # 从最终 state 中取出 report_json，校验还原为 SurveyReport 对象返回给调用方
    return SurveyReport.model_validate(state["report_json"])
