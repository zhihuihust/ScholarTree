import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from openai import APIConnectionError, AsyncOpenAI, BadRequestError

from scholartree.agent.bottom_up_aggregator import aggregate_tree
from scholartree.agent.graph import build_scholartree_graph, run_scholartree
from scholartree.agent.het_controller import (
    HETController,
    InvalidAction,
    TrajectoryRecorder,
    bind_evidence,
    build_blackboard,
    fallback_action,
    observed_chunks,
    parse_json,
    validate_action,
)
from scholartree.agent.llm_client import (
    JSON_OBJECT,
    LLMResponse,
    OpenAICompatibleClient,
    ScriptedMockLLMClient,
    UsageTrackingClient,
)
from scholartree.agent.top_down_explorer import explore_frontier_step
from scholartree.agent.traceable_writer import (
    CitationEntry,
    SurveyCritique,
    SurveyReport,
    critique_survey_report,
    evaluate_report_quality,
    verify_citations,
    write_traceable_survey,
)
from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import EvidenceItem, HETTree
from scholartree.resilience import CircuitOpenError

TOPIC = "Compare LLM coding agents on SWE-bench Verified and token cost"
HIT = {"paper_id": "paper", "chunk_id": "chunk", "title": "Title", "content": "A real quote."}


@pytest.fixture
def bus(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(tmp_path / "arxiv_cache"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "lexical")
    return MCPToolBus(mode="in_process")


def call(query):
    return {
        "action_type": "ToolCall",
        "reasoning": "Retrieve evidence.",
        "tool_name": "hybrid_search_fulltext",
        "tool_args": {"query": query},
    }


def leaf(**evidence):
    return {
        "action_type": "ConfirmLeaf",
        "reasoning": "Summarize evidence.",
        "summary_h": "A finding.",
        "extracted_evidence": [
            {"paper_id": "paper", "source_chunk_id": "chunk", "claim": "A finding", **evidence}
        ],
    }


def test_messages_expose_only_isolated_branch_observations(bus):
    tree = HETTree.create_root("root")
    controller = HETController(ScriptedMockLLMClient(), [], max_depth=3, max_nodes=24)
    root_system, _ = controller.build_messages(tree, tree.root_id)
    assert "Depth: 0/3. Tree nodes: 1/24" in root_system["content"]
    assert "remaining budget: 23; active frontier siblings: 1" in root_system["content"]
    tree.nodes["N0"].summary_h = "parent compressed"
    first, second = tree.split_node("N0", ["first", "second"], scopes=["core", "focused"])
    first.summary_h = "sibling compressed"
    tree.record_observation(first.node_id, "tool", {}, "PRIVATE RAW SIBLING")
    tree.record_observation(second.node_id, "tool", {}, "OWN RAW")
    system, user = controller.build_messages(tree, second.node_id)
    assert "Depth: 1/3. Tree nodes: 3/24" in system["content"]
    assert "remaining budget: 21; active frontier siblings: 2" in system["content"]
    assert "Allowed now: ToolCall, ConfirmLeaf, Abort, SplitSubTopics." in system["content"]
    assert controller.split_slots(tree, first) == 4
    assert controller.split_slots(tree, second) == 4
    context = json.loads(user["content"])
    assert context == tree.get_isolated_context(second.node_id)
    assert context["parent_summary"] == "parent compressed"
    assert context["prev_sibling_summary"] == "sibling compressed"
    assert "OWN RAW" in user["content"]
    assert "PRIVATE RAW SIBLING" not in user["content"]

    child, _ = tree.split_node(second.node_id, ["child", "sibling"])
    deepest, _ = tree.split_node(child.node_id, ["deepest", "sibling"])
    deepest_system, _ = controller.build_messages(tree, deepest.node_id)
    assert controller.split_slots(tree, deepest) == 0
    assert "Allowed now: ToolCall, ConfirmLeaf, Abort." in deepest_system["content"]


def test_blackboard_stays_compact_and_preserves_isolated_user_context():
    tree = HETTree.create_root("root")
    assert build_blackboard(tree, "N0") == ""
    first, second = tree.split_node("N0", ["first", "second"])
    sibling, current, same = tree.split_node(first.node_id, ["sibling", "current", "covered"])
    other, uncle = tree.split_node(second.node_id, ["other covered", "uncle"])
    tree.record_observation(sibling.node_id, "tool", {}, "PRIVATE RAW SIBLING")
    tree.record_observation(uncle.node_id, "tool", {}, "PRIVATE RAW UNCLE")
    tree.record_observation(current.node_id, "tool", {}, "OWN RAW")
    for node, paper_id in ((same, "same-branch-paper"), (other, "other-branch-paper")):
        tree.confirm_leaf(
            node.node_id,
            "Summary",
            [EvidenceItem(claim="Finding", paper_id=paper_id, source_chunk_id="chunk")],
        )
    notes = ["Retry with broader search terms."]
    board = build_blackboard(tree, current.node_id, notes=notes)
    assert "Tree outline:" in board and f"{current.node_id} [exploring] (current)" in board
    assert "Papers already covered in other branches:\nother-branch-paper" in board
    assert "same-branch-paper" not in board
    assert "Reflection notes:\n- Retry with broader search terms." in board
    assert "RAW" not in board
    assert "Papers already covered" not in build_blackboard(tree, tree.root_id)
    assert len(board) <= 800
    truncated = build_blackboard(tree, current.node_id, notes=notes, max_chars=64)
    assert len(truncated) <= 64 and truncated.endswith("...")
    assert notes[0] in truncated

    model = ScriptedMockLLMClient()
    controller = HETController(model, [], enable_blackboard=True, blackboard_notes=notes)
    system, user = controller.build_messages(tree, current.node_id)
    default_system, default_user = HETController(model, []).build_messages(tree, current.node_id)
    assert user == default_user
    assert json.loads(user["content"]) == tree.get_isolated_context(current.node_id)
    assert set(json.loads(user["content"])) == {
        "node_id", "sub_topic", "depth", "summary_h", "parent_summary",
        "prev_sibling_summary", "local_observations",
    }
    assert system["content"] == (
        default_system["content"]
        + "\n\nGlobal index blackboard (avoid duplicating sibling/uncle branches):\n" + board
    )
    assert "PRIVATE RAW" not in system["content"] + user["content"]


@pytest.mark.asyncio
async def test_schema_retries_record_failures_and_ground_evidence(bus, tmp_path):
    tree = HETTree.create_root("topic")
    tree.record_observation("N0", "hybrid_search_fulltext", {"query": "prior"}, [HIT])
    response = leaf(source_quote="A paraphrase.", paper_title="Model's wrong title")
    outputs = iter(
        ["{", leaf(source_chunk_id="fabricated"), f"```json\n{json.dumps(response)}\n```"]
    )
    client = ScriptedMockLLMClient(lambda messages: next(outputs))
    path = tmp_path / "traces" / "actions.jsonl"
    controller = HETController(client, await bus.list_tools(), recorder=TrajectoryRecorder(path))
    action, total = await controller.decide(tree, "N0")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["error_type"] for row in records] == [
        "json_parse_error",
        "schema_validation_error",
        None,
    ]
    assert len({row["decision_id"] for row in records}) == 1
    assert records[-1]["is_valid"] is True
    assert total == sum(row["token_usage"] for row in records)
    assert action.extracted_evidence[0].paper_title == HIT["title"]
    assert action.extracted_evidence[0].source_quote == HIT["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "output", "error"),
    [
        (3, call("  PRIOR  "), "duplicate_query"),
        (1, call("new"), "excessive_tool_calls"),
        (
            3,
            {"action_type": "SplitSubTopics", "reasoning": "Expand.", "sub_topics": ["one", "two"]},
            "schema_validation_error",
        ),
    ],
)
async def test_guardrails_fall_back_with_grounded_evidence(bus, tmp_path, budget, output, error):
    tree = HETTree.create_root("topic")
    tree.record_observation("N0", "hybrid_search_fulltext", {"query": "prior"}, [HIT])
    path = tmp_path / "actions.jsonl"
    controller = HETController(
        ScriptedMockLLMClient(lambda messages: output),
        await bus.list_tools(),
        max_depth=0,
        max_tool_calls_per_node=budget,
        recorder=TrajectoryRecorder(path),
    )
    action, _ = await controller.decide(tree, "N0")
    assert action.action_type == "ConfirmLeaf"
    assert action.extracted_evidence[0].source_quote == HIT["content"]
    assert [json.loads(line)["error_type"] for line in path.read_text().splitlines()] == [error] * 3


@pytest.mark.parametrize("paper_count", [2, 7])
def test_fallback_prefers_distinct_papers_before_filling_with_remaining_chunks(paper_count):
    tree = HETTree.create_root("topic")
    hits = [{**HIT, "chunk_id": f"chunk-{index}"} for index in range(7)]
    hits += [{**HIT, "paper_id": f"paper-{index}"} for index in range(1, paper_count)]
    tree.record_observation("N0", "hybrid_search_fulltext", {"query": "prior"}, hits)
    action = fallback_action(tree.nodes["N0"], "Fallback.")
    expected = [("paper", "chunk-0")]
    expected += [(f"paper-{index}", "chunk") for index in range(1, min(paper_count, 6))]
    expected += [("paper", f"chunk-{index}") for index in range(1, 7 - len(expected))]
    assert [(item.paper_id, item.source_chunk_id) for item in action.extracted_evidence] == expected


def test_empty_leaf_is_rejected_until_tool_budget_is_spent():
    tree = HETTree.create_root("topic")
    tree.record_observation("N0", "fetch_arxiv_fulltext", {}, [{"error": "fulltext_unavailable"}])
    node = tree.nodes["N0"]
    payload = {**leaf(), "extracted_evidence": []}
    with pytest.raises(InvalidAction, match="No citable evidence extracted yet") as error:
        validate_action(payload, node, {}, remaining_splits=0, max_tool_calls=2)
    assert error.value.error_type == "schema_validation_error"
    assert fallback_action(node, "Fallback.").action_type == "Abort"
    action = validate_action(payload, node, {}, remaining_splits=0, max_tool_calls=1)
    assert action.action_type == "ConfirmLeaf" and not action.extracted_evidence


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "hits_count", "error"),
    [
        ({"error": "fulltext_unavailable"}, 0, "fulltext_unavailable"),
        ([{"error": "fulltext_unavailable"}, {"error": "timeout"}], 0, "fulltext_unavailable"),
        ([{"error": "timeout"}, HIT, {**HIT, "chunk_id": "extra", "error": "partial"}], 2, None),
        ([], 0, None),
    ],
)
async def test_tool_finished_counts_non_error_hits(bus, monkeypatch, result, hits_count, error):
    monkeypatch.setattr(bus, "call_tool", AsyncMock(return_value=result))
    controller = HETController(
        ScriptedMockLLMClient(lambda messages: call("query")), await bus.list_tools()
    )
    events = []
    await explore_frontier_step(
        HETTree.create_root("topic"), controller, bus, on_event=events.append
    )
    started, finished = events
    assert started["step_id"] == finished["step_id"]
    assert finished["type"] == "tool_finished"
    assert (finished["hits_count"], finished["error"]) == (hits_count, error)


@pytest.mark.asyncio
async def test_siblings_call_tools_concurrently(bus, monkeypatch):
    tree = HETTree.create_root("topic")
    first, second = tree.split_node("N0", ["first", "second"])
    arrived = []
    both = asyncio.Event()
    real_call = bus.call_tool

    async def synchronized(name, args):
        arrived.append(args["query"])
        if len(arrived) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=3)
        return await real_call(name, args)

    monkeypatch.setattr(bus, "call_tool", synchronized)
    descriptions = await bus.list_tools()
    controller = HETController(
        ScriptedMockLLMClient(
            lambda messages: call(json.loads(messages[-1]["content"])["sub_topic"])
        ),
        descriptions,
    )
    _, stats = await explore_frontier_step(tree, controller, bus, max_concurrency=2)
    assert stats["total_tool_calls"] == len(arrived) == 2
    assert first.local_observations[0]["tool_args"]["query"] == "first"
    assert second.local_observations[0]["tool_args"]["query"] == "second"


@pytest.mark.asyncio
@pytest.mark.parametrize("child_count", [2, 4])
@pytest.mark.parametrize("slots_left", [0, 1])
async def test_sibling_that_loses_split_slots_searches_as_a_leaf(
    bus, monkeypatch, child_count, slots_left
):
    tree = HETTree.create_root("topic")
    first, second = tree.split_node("N0", ["first", "second"])
    max_nodes = len(tree.nodes) + child_count + slots_left
    monkeypatch.setattr(bus, "call_tool", AsyncMock(return_value=[HIT]))
    events = []
    splitters = []

    def model(messages):
        system, user = (message["content"] for message in messages)
        allowed = system.split("Allowed now: ", 1)[1].split(".", 1)[0].split(", ")
        node = json.loads(user)
        if "SplitSubTopics" in allowed:
            splitters.append(node["node_id"])
            return {
                "action_type": "SplitSubTopics",
                "reasoning": "Expand.",
                "sub_topics": [f"Area {index}" for index in range(child_count)],
                "sub_topic_scopes": ["core", *(["focused"] * (child_count - 1))],
            }
        assert allowed == ["ToolCall", "ConfirmLeaf", "Abort"]
        if not node["local_observations"]:
            return call(node["sub_topic"])
        return leaf(source_quote=HIT["content"])

    controller = HETController(
        ScriptedMockLLMClient(model), await bus.list_tools(), max_nodes=max_nodes
    )
    await explore_frontier_step(tree, controller, bus, on_event=events.append)
    assert splitters == [first.node_id, second.node_id]
    assert len(tree.nodes) == max_nodes - slots_left
    assert first.status == "split"
    assert [tree.nodes[key].branch_scope for key in first.children_ids] == [
        "core",
        *(["focused"] * (child_count - 1)),
    ]
    assert second.status == "exploring" and second.tool_calls_count == 0
    assert all(event["node_id"] != second.node_id for event in events)

    await explore_frontier_step(tree, controller, bus, on_event=events.append)
    assert second.status == "exploring" and second.tool_calls_count == 1
    assert second.local_observations[0]["tool_args"]["query"] == second.sub_topic
    await explore_frontier_step(tree, controller, bus, on_event=events.append)
    assert second.status == "leaf_confirmed"
    assert second.evidence_e[0].source_quote == HIT["content"]
    assert [event["type"] for event in events if event["node_id"] == second.node_id] == [
        "tool_started",
        "tool_finished",
        "node_confirmed",
    ]


@pytest.mark.asyncio
async def test_concurrent_split_trims_scopes_with_topics(bus):
    tree = HETTree.create_root("topic")
    first, second = tree.split_node("N0", ["first", "second"])

    def split(messages):
        scope = (
            "focused" if json.loads(messages[-1]["content"])["node_id"] == first.node_id else "core"
        )
        return {
            "action_type": "SplitSubTopics",
            "reasoning": "Explore.",
            "sub_topics": ["One", "Two", "Three"],
            "sub_topic_scopes": [scope, "focused", "core"],
        }

    controller = HETController(ScriptedMockLLMClient(split), [], max_nodes=8)
    await explore_frontier_step(tree, controller, bus)
    assert len(first.children_ids) == 3
    assert [
        (tree.nodes[key].sub_topic, tree.nodes[key].branch_scope) for key in second.children_ids
    ] == [
        ("One", "core"),
        ("Two", "focused"),
    ]
    assert len(tree.nodes) == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_depth", "max_nodes"), [(0, 12), (2, 2)])
async def test_unavailable_split_retries_then_searches_untouched_node(bus, max_depth, max_nodes):
    tree = HETTree.create_root("focused topic")
    attempts = []

    def split(messages):
        system, user = (message["content"] for message in messages)
        assert "Allowed now: ToolCall, ConfirmLeaf, Abort." in system
        attempts.append(user)
        return {"action_type": "SplitSubTopics", "reasoning": "Expand.", "sub_topics": ["a", "b"]}

    controller = HETController(
        ScriptedMockLLMClient(split),
        await bus.list_tools(),
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    action, _ = await controller.decide(tree, tree.root_id)
    assert len(attempts) == 3
    assert "SplitSubTopics is unavailable" in attempts[-1]
    assert action.action_type == "ToolCall" and action.tool_name == "search_arxiv_metadata"
    assert action.tool_args == {"query": tree.topic}


@pytest.mark.asyncio
async def test_completed_sibling_streams_before_a_slow_tool_finishes(bus, monkeypatch):
    tree = HETTree.create_root("topic")
    first, second = tree.split_node("N0", ["slow lookup", "ready leaf"])
    tree.record_observation(second.node_id, "hybrid_search_fulltext", {"query": "prior"}, [HIT])
    confirmed = asyncio.Event()
    events = []

    async def slow_tool(name, args):
        await asyncio.wait_for(confirmed.wait(), timeout=2)
        return [HIT]

    def record(event):
        events.append((event["node_id"], event["type"]))
        if event["type"] == "node_confirmed":
            confirmed.set()
        if event["type"] == "tool_finished":
            assert event["error"] is None

    monkeypatch.setattr(bus, "call_tool", slow_tool)
    controller = HETController(
        ScriptedMockLLMClient(
            lambda messages: (
                call("slow")
                if json.loads(messages[-1]["content"])["node_id"] == first.node_id
                else leaf(source_quote=HIT["content"])
            )
        ),
        await bus.list_tools(),
    )
    await explore_frontier_step(tree, controller, bus, on_event=record)
    assert events == [
        (first.node_id, "tool_started"),
        (second.node_id, "node_confirmed"),
        (first.node_id, "tool_finished"),
    ]


@pytest.mark.asyncio
async def test_postorder_deduplication_and_citation_cleanup(bus):
    tree = HETTree.create_root("Topic")
    first, second = tree.split_node("N0", ["first", "second"])
    left, right = tree.split_node(first.node_id, ["left", "right"])
    evidence = EvidenceItem(
        claim="Paper reports a measurement",
        paper_id="paper",
        paper_title="Title",
        year=2024,
        source_chunk_id="chunk",
        source_quote=HIT["content"],
        metric_table={"benchmark": "Benchmark", "method": "Method", "accuracy": 95},
    )
    another_claim = evidence.model_copy(update={"evidence_id": "ev_claim", "claim": "Same passage"})
    extra_chunk = evidence.model_copy(
        update={
            "evidence_id": "ev_extra",
            "source_chunk_id": "extra",
            "source_quote": "Extra quote.",
        }
    )
    other_paper = evidence.model_copy(
        update={"evidence_id": "ev_other", "paper_id": "other", "paper_title": "Other"}
    )
    tree.confirm_leaf(left.node_id, "Compressed evidence.", [evidence, another_claim])
    tree.confirm_leaf(right.node_id, "Compressed evidence.", [evidence, extra_chunk])
    tree.confirm_leaf(second.node_id, "Compressed evidence.", [other_paper])
    order = []

    def synthesize(messages):
        context = json.loads(messages[-1]["content"])
        order.append(context["sub_topic"])
        assert "local_observations" not in messages[-1]["content"]
        assert context["reconciled_tables"][0]["rows"][0]["accuracy"] == 95
        return f"Summary of {context['sub_topic']}"

    _, tables, tokens = await aggregate_tree(tree, ScriptedMockLLMClient(synthesize), bus)
    assert order == ["first", "Topic"]
    assert len(tree.nodes["N0"].evidence_e) == 4
    assert len(tables["tables"][0]["rows"]) == 2
    assert tokens == sum(node.token_usage for node in tree.nodes.values())

    draft = "# Report\n\nEvidence [1]. Unsupported [9].\n\n## References\n[78] invented"

    def write(messages):
        context = json.loads(messages[-1]["content"])
        assert [(row["evidence_count"], row["paper_count"]) for row in context["sections"]] == [
            (4, 2),
            (3, 1),
            (1, 1),
            (2, 1),
            (2, 1),
        ]
        registry = context["evidence_registry"]
        assert [(row["index"], row["paper_id"], row["source_chunk_id"]) for row in registry] == [
            (1, "paper", "chunk"),
            (1, "paper", "chunk"),
            (1, "paper", "extra"),
            (2, "other", "chunk"),
        ]
        return draft

    report, _ = await write_traceable_survey(tree, tables, ScriptedMockLLMClient(write))
    assert report.metrics["valid_citation_rate"] == report.metrics["citation_coverage"] == 0.5
    assert "[9]" not in report.markdown and "[78]" not in report.markdown
    primary, other = report.citations
    assert report.traceability_links == {"1": primary, "2": other}
    assert primary.node_path == ["N0", "N0.1", left.node_id]
    assert primary.supporting_chunks[0] == {
        "evidence_id": evidence.evidence_id,
        "source_chunk_id": evidence.source_chunk_id,
        "source_quote": evidence.source_quote,
        "claim": evidence.claim,
        "node_id": left.node_id,
        "node_path": primary.node_path,
        "metric_table": evidence.metric_table,
    }
    assert [(item["claim"], item["node_id"]) for item in primary.supporting_chunks] == [
        (evidence.claim, left.node_id),
        (another_claim.claim, left.node_id),
        (extra_chunk.claim, right.node_id),
    ]
    refs = report.markdown.split("## References\n\n", 1)[1].splitlines()
    assert len(refs) == 2 and refs[0].startswith("- [1] Title — `paper` (2024)")
    assert refs[0].count(f"`chunk` (node `{left.node_id}`)") == 1
    assert f"`extra` (node `{right.node_id}`)" in refs[0]
    assert refs[1].startswith("- [2] Other — `other`")


def test_verify_citations_renumbers_in_first_appearance_order():
    citations = [
        CitationEntry(
            index=index,
            evidence_id=f"evidence-{index}",
            paper_id=f"paper-{index}",
            paper_title=f"Paper {index}",
            year=None,
            source_chunk_id=f"chunk-{index}",
            source_quote=f"Quote {index}",
            node_id=f"N0.{index}",
            node_path=["N0", f"N0.{index}"],
        )
        for index in (1, 2, 3)
    ]
    first, uncited, third = citations
    markdown, metrics = verify_citations(
        "First claim [3]. Second claim [1]. Follow-up [3]. Unsupported [99].", citations
    )
    body, references = markdown.split("\n\n## References\n\n")
    assert re.findall(r"\[([0-9]+)\]", body) == ["1", "2", "1"]
    assert metrics["valid_citation_rate"] == metrics["citation_coverage"] == 0.75
    assert citations == [
        third.model_copy(update={"index": 1}),
        first.model_copy(update={"index": 2}),
        uncited.model_copy(update={"index": 3}),
    ]
    assert references.splitlines() == [
        "- [1] Paper 3 — `paper-3`, chunk `chunk-3` (node `N0.3`).",
        "- [2] Paper 1 — `paper-1`, chunk `chunk-1` (node `N0.1`).",
        "- [3] Paper 2 — `paper-2`, chunk `chunk-2` (node `N0.2`).",
    ]
    report = SurveyReport(
        topic="Test",
        markdown=markdown,
        citations=citations,
        reconciled_tables={},
        metrics=metrics,
        tree={},
        traceability_links={str(entry.index): entry for entry in citations},
    )
    assert report.traceability_links["1"].paper_id == third.paper_id
    assert report.traceability_links["2"].paper_id == first.paper_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "topic", "abstract", "references", "generic_heading"),
    [
        (
            "en",
            "How do sparse and dense retrieval methods compare?",
            "Abstract",
            "References",
            "Core Research Directions and Methodologies",
        ),
        ("zh", "稀疏检索和稠密检索方法有何差异？", "摘要", "参考文献", "核心研究方向与方法剖析"),
    ],
)
async def test_writer_maps_sections_to_tree_depth(
    language, topic, abstract, references, generic_heading
):
    tree = HETTree.create_root(topic)
    sparse, dense = tree.split_node(tree.root_id, ["Sparse retrieval", "Dense retrieval"])
    lexical, learned = tree.split_node(sparse.node_id, ["Lexical matching", "Learned sparsity"])
    expansion, weighting = tree.split_node(learned.node_id, ["Term expansion", "Term weighting"])
    for leaf_node in (dense, lexical, expansion, weighting):
        tree.confirm_leaf(leaf_node.node_id, "Findings.", [])

    def write(messages):
        prompt = messages[0]["content"]
        assert "publication-style" in prompt and f"## {abstract}" in prompt
        assert "exact research question (topic) as the H1" in prompt
        assert "topic-specific outline from the HET tree in sections" in prompt
        assert "depth-1 technical themes distinct numbered `##`" in prompt
        assert "depth-2 sub-branches to numbered `###`" in prompt
        assert "`#### 2.1.1 ...`" in prompt
        assert "depth-3 branches when evidence_count and paper_count warrant" in prompt
        assert f"## 2. {generic_heading}" not in prompt
        _, _, payload = messages[-1]["content"].partition("\n")
        context = json.loads(payload)
        assert context["topic"] == topic and context["language"] == language
        assert {
            row["node_id"]: (row["depth"], row["parent_id"]) for row in context["sections"]
        } == {
            tree.root_id: (0, None),
            sparse.node_id: (1, tree.root_id),
            dense.node_id: (1, tree.root_id),
            lexical.node_id: (2, sparse.node_id),
            learned.node_id: (2, sparse.node_id),
            expansion.node_id: (3, learned.node_id),
            weighting.node_id: (3, learned.node_id),
        }
        return f"# {topic}\n\n## {abstract}"

    report, _ = await write_traceable_survey(
        tree, {}, ScriptedMockLLMClient(write), language=language, history=[]
    )
    assert report.markdown.rstrip() == f"# {topic}\n\n## {abstract}\n\n## {references}"


@pytest.fixture
def section_tree():
    tree = HETTree.create_root("Retrieval methods")
    sparse, dense = tree.split_node(tree.root_id, ["Sparse", "Dense"])
    lexical, learned = tree.split_node(sparse.node_id, ["Lexical", "Learned"])
    expansion, weighting = tree.split_node(learned.node_id, ["Expansion", "Weighting"])
    shared = EvidenceItem(
        paper_id="shared",
        paper_title="Shared paper",
        source_chunk_id="shared-chunk",
        source_quote="Shared quote",
        claim="Shared claim",
    )
    quantitative = EvidenceItem(
        paper_id="sparse",
        paper_title="Sparse paper",
        source_chunk_id="sparse-metric",
        source_quote="Sparse result",
        claim="Sparse result",
        metric_table={"benchmark": "Evaluation", "method": "Sparse", "accuracy": 95},
    )
    dense_item = EvidenceItem(
        paper_id="dense",
        paper_title="Dense paper",
        source_chunk_id="dense-chunk",
        source_quote="Dense branch quote",
        claim="Dense result",
    )
    tree.confirm_leaf(lexical.node_id, "Lexical results", [shared])
    tree.confirm_leaf(expansion.node_id, "Expansion results", [quantitative])
    tree.confirm_leaf(
        weighting.node_id,
        "Weighting results",
        [
            quantitative.model_copy(update={"claim": "Repeated discussion", "metric_table": {}}),
            quantitative.model_copy(
                update={"claim": "Additional metric", "source_chunk_id": "metric-2"}
            ),
        ],
    )
    tree.confirm_leaf(dense.node_id, "Dense results", [dense_item, shared])
    tables = {
        "tables": [
            {
                "benchmark": "Evaluation",
                "rows": [
                    {"paper_id": "sparse", "method": "Sparse", "accuracy": 95},
                    {"paper_id": "dense", "method": "Dense", "accuracy": 97},
                ],
            }
        ],
        "conflicts": [{"paper_id": "dense", "differences": {"accuracy": [97, 98]}}],
    }
    return tree, tables


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "language", "abstract", "references"),
    [
        (True, "en", "Abstract", "References"),
        (False, "zh", "摘要", "参考文献"),
    ],
)
async def test_tree_writer_scopes_evidence_and_streams_sections_in_order(
    section_tree, stream, language, abstract, references
):
    tree, tables = section_tree
    plan = {
        "sections": [
            {"kind": "intro", "heading": "1. Retrieval taxonomy", "node_ids": ["N0"]},
            {
                "kind": "theme",
                "heading": "## 2. Sparse",
                "node_ids": ["N0.1", "missing", 7],
                "subheadings": ["### 2.1 Expansion", "#### 2.1.1 Weighting", "## Invalid"],
            },
            {"kind": "theme", "heading": "### 3. Dense", "node_ids": ["N0.2"]},
            {"kind": "synthesis", "heading": "## 4. Evaluation", "node_ids": ["N0"]},
            {"kind": "limitations", "heading": "## 5. Gaps", "node_ids": ["N0"]},
            {"kind": "abstract", "heading": "Wrong abstract title", "node_ids": ["N0"]},
            {"kind": "synthesis", "heading": references, "node_ids": ["N0"]},
        ]
    }
    headings = [
        f"## {abstract}",
        "## 1. Retrieval taxonomy",
        "## 2. Sparse",
        "## 3. Dense",
        "## 4. Evaluation",
        "## 5. Gaps",
    ]
    budgets = (
        [
            ("200–320",),
            ("350–550",),
            ("700–1,400", "220–400", "150–250"),
            ("500–900",),
            ("350–600",),
        ]
        if language == "zh"
        else [
            ("140–220",),
            ("220–380",),
            ("450–900", "140–260", "100–170"),
            ("350–600",),
            ("220–400",),
        ]
    )
    ranges_by_kind = dict(zip(("abstract", "intro", "theme", "synthesis", "limitations"), budgets))
    calls, events, finished = [], [], []

    def response(content):
        return LLMResponse(
            content=content, prompt_tokens=11, completion_tokens=7, total_tokens=18, model="test"
        )

    def write(messages):
        context = json.loads(messages[-1]["content"])
        spec = context["section"]
        idx = len(finished)
        heading = headings[idx]
        prompt = messages[0]["content"]
        assert prompt.startswith("Traceable survey writer.")
        assert heading in prompt
        assert "Stay strictly within the section length budget" in prompt
        assert context["length_budget"] in prompt
        assert all(budget in context["length_budget"] for budget in ranges_by_kind[spec["kind"]])
        assert spec["heading"] == heading
        assert context["previous_sections_digest"] == [
            f"{prev}: {body}" for prev, body in zip(headings, finished)
        ]
        registry = context.get("evidence_registry")
        if spec["kind"] == "abstract":
            assert "exactly one concise academic paragraph" in prompt
            assert "Omit individual papers and citation brackets" in prompt
            assert "Cite substantive claims" not in prompt
            assert {"evidence_registry", "reconciled_tables", "conflicts"}.isdisjoint(context)
            assert {entry["node_id"] for entry in context["sections"]} == {"N0", "N0.1", "N0.2"}
            assert "Dense results" in messages[-1]["content"]
            assert "source_quote" not in messages[-1]["content"]
            text = "The literature compares sparse and dense retrieval."
        elif heading == "## 2. Sparse":
            assert spec["node_ids"] == ["N0.1", "N0.1.1", "N0.1.2", "N0.1.2.1", "N0.1.2.2"]
            assert spec["subheadings"] == ["### 2.1 Expansion", "#### 2.1.1 Weighting"]
            assert {entry["node_id"] for entry in context["sections"]} == set(spec["node_ids"])
            assert {entry["node_id"] for entry in registry} == {"N0.1.1", "N0.1.2.1", "N0.1.2.2"}
            assert {entry["paper_id"] for entry in registry} == {"shared", "sparse"}
            assert "Dense branch quote" not in messages[-1]["content"]
            assert context["reconciled_tables"][0]["rows"] == tables["tables"][0]["rows"][:1]
            assert not context["conflicts"]
            text = "### 2.1 Expansion\n\nSparse evidence [2]."
        elif heading == "## 3. Dense":
            assert [
                (entry["paper_id"], entry["index"], entry["node_id"]) for entry in registry
            ] == [
                ("dense", 3, "N0.2"),
                ("shared", 1, "N0.2"),
            ]
            text = "Dense evidence [3] and shared evidence [1]."
        elif spec["kind"] == "synthesis":
            assert context["reconciled_tables"] == tables["tables"]
            assert context["conflicts"] == tables["conflicts"]
            assert [entry["source_chunk_id"] for entry in registry] == [
                "shared-chunk",
                "sparse-metric",
                "metric-2",
                "dense-chunk",
            ]
            text = "The protocols differ [2][3]."
        else:
            assert [entry["index"] for entry in registry] == [1, 2, 3]
            assert all(entry["depth"] <= 2 for entry in context["sections"])
            assert context["conflicts"] == tables["conflicts"]
            text = "Dense retrieval [3] and shared evidence [1] motivate this taxonomy."
        finished.append(" ".join(text.split()))
        # A provider can split H1 and references headings across arbitrary deltas.
        return response(
            f"\n# Repeated title\n\n{heading}\n\n{text}\n\n## {references}\nBogus [99]\n"
        )

    class Client:
        async def acomplete(self, messages, *, response_format=None):
            calls.append("complete")
            if len(calls) == 1:
                assert response_format == JSON_OBJECT
                prompt = messages[0]["content"]
                assert "Aim for 6–7 main sections with 2–3 themes" in prompt
                assert "a depth-3 branch has substantial distinct evidence" in prompt
                payload = json.loads(messages[-1]["content"])
                assert set(payload) == {"topic", "language", "sections", "benchmark_names"}
                assert payload["benchmark_names"] == ["Evaluation"]
                assert payload["language"] == language
                assert {item["node_id"] for item in payload["sections"]} == tree.nodes.keys()
                assert "Dense branch quote" not in messages[-1]["content"]
                return response(json.dumps(plan))
            assert not stream and response_format is None
            return write(messages)

        async def astream_complete(self, messages, *, on_delta):
            assert stream
            calls.append("stream")
            answer = write(messages)
            before = len(events)
            for char in answer.content:
                on_delta(char)
            assert len(events) > before
            return answer

    report, tokens = await write_traceable_survey(
        tree, tables, Client(), language=language, on_event=events.append, stream=stream
    )
    assert calls == ["complete"] + ["stream" if stream else "complete"] * len(headings)
    draft, refs = report.markdown.split(f"\n\n## {references}\n\n")
    assert draft.startswith(f"# {tree.topic}\n\n## {abstract}\n\n")
    assert [line for line in draft.splitlines() if line.startswith("## ")] == headings
    assert "Bogus" not in report.markdown and "Repeated title" not in report.markdown
    assert re.findall(r"\[([0-9]+)\]", draft) == ["1", "2", "3", "1", "2", "3", "1", "1", "2"]
    chunk, node, sep, end = (
        ("切片", "节点", "，", "。") if language == "zh" else ("chunk", "node", ", ", ".")
    )
    location = sep + chunk
    assert refs.splitlines() == [
        f"- [1] Dense paper — `dense`{location} `dense-chunk` ({node} `N0.2`){end}",
        f"- [2] Shared paper — `shared`{location} `shared-chunk` ({node} `N0.1.1`){end}",
        f"- [3] Sparse paper — `sparse`{location} `sparse-metric` ({node} `N0.1.2.1`)"
        f"{location} `sparse-metric` ({node} `N0.1.2.2`)"
        f"{location} `metric-2` ({node} `N0.1.2.2`){end}",
    ]
    assert [(entry.index, entry.paper_id) for entry in report.citations] == [
        (1, "dense"),
        (2, "shared"),
        (3, "sparse"),
    ]
    assert report.traceability_links == {str(entry.index): entry for entry in report.citations}
    assert report.traceability_links["1"].source_quote == "Dense branch quote"
    assert report.traceability_links["1"].node_id == "N0.2"
    assert report.metrics["citation_coverage"] == pytest.approx(5 / 6)
    assert report.metrics["valid_citation_rate"] == 1.0
    chunks = [event for event in events if event["type"] == "writer_chunk"]
    if stream:
        assert chunks[0]["delta"] == f"# {tree.topic}\n\n"
        assert all(event["node_id"] == tree.root_id for event in chunks)
        streamed = "".join(event["delta"] for event in chunks)
        streamed_markers = re.findall(r"\[([0-9]+)\]", streamed)
        assert streamed_markers == ["3", "1", "2", "3", "1", "2", "3", "3", "1"]
        assert re.sub(r"\[[0-9]+\]", "", streamed) == re.sub(r"\[[0-9]+\]", "", draft)
    else:
        assert not chunks
    assert events[-1]["type"] == "writer_finished"
    assert events[-1]["prompt_tokens"] == 11 * len(calls)
    assert events[-1]["completion_tokens"] == 7 * len(calls)
    assert events[-1]["citation_count"] == report.metrics["citation_count"]
    assert tokens == 18 * len(calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("outline", ["{broken", '{"sections":[{"heading":"A","kind":"theme"}]}'])
async def test_invalid_outline_falls_back_to_single_stream_and_counts_usage(section_tree, outline):
    tree, tables = section_tree
    events = []
    plan = LLMResponse(
        content=outline, prompt_tokens=13, completion_tokens=5, total_tokens=18, model="test"
    )
    draft = LLMResponse(
        content="# Survey\n\n## Abstract\n\nRetrieval evidence [1].",
        prompt_tokens=21,
        completion_tokens=9,
        total_tokens=30,
        model="test",
    )

    async def stream(messages, *, on_delta):
        assert "publication-style academic review" in messages[0]["content"]
        on_delta(draft.content)
        return draft

    client = SimpleNamespace(
        acomplete=AsyncMock(return_value=plan), astream_complete=AsyncMock(side_effect=stream)
    )
    report, tokens = await write_traceable_survey(tree, tables, client, on_event=events.append)
    assert client.acomplete.await_args.kwargs == {"response_format": JSON_OBJECT}
    assert client.acomplete.await_count == client.astream_complete.await_count == 1
    assert [event["delta"] for event in events if event["type"] == "writer_chunk"] == [
        draft.content
    ]
    assert report.markdown.startswith(draft.content)
    assert tokens == 48
    assert events[-1]["prompt_tokens"] == 34 and events[-1]["completion_tokens"] == 14


@pytest.mark.asyncio
async def test_checkpointer_resumes_at_writer_without_repeating_committed_steps(bus, tmp_path):
    writer_started = asyncio.Event()

    class InterruptedMock(ScriptedMockLLMClient):
        async def acomplete(self, messages, **kwargs):
            if messages[0]["content"].startswith("Traceable survey writer"):
                writer_started.set()
                await asyncio.Future()
            return await super().acomplete(messages, **kwargs)

    options = {
        "tool_bus": bus,
        "checkpoint_db": str(tmp_path / "checkpoint.sqlite"),
        "thread_id": "demo",
    }
    run = asyncio.create_task(run_scholartree(TOPIC, llm_client=InterruptedMock(), **options))
    await asyncio.wait_for(writer_started.wait(), timeout=10)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    mock = ScriptedMockLLMClient()
    async with AsyncSqliteSaver.from_conn_string(options["checkpoint_db"]) as saver:
        app = build_scholartree_graph(mock, bus).compile(checkpointer=saver)
        snapshot = await app.aget_state({"configurable": {"thread_id": "demo"}})
    assert snapshot.next == ("write_report",)
    assert snapshot.values["total_tool_calls"] == 7

    async def writer_only(messages):
        assert messages[0]["content"].startswith("Traceable survey writer")
        return (await mock.acomplete(messages)).content

    report = await run_scholartree(TOPIC, llm_client=ScriptedMockLLMClient(writer_only), **options)
    assert report.metrics["total_tool_calls"] == 7
    assert report.metrics["valid_citation_rate"] == report.metrics["citation_coverage"] == 1.0
    assert report.metrics["total_tokens"] == (
        report.metrics["prompt_tokens"] + report.metrics["completion_tokens"]
    )
    assert report.reconciled_tables["tables"] and report.citations
    assert (
        report.trace_events[: len(snapshot.values["trace_events"])]
        == snapshot.values["trace_events"]
    )
    assert report.retrieved_papers
    assert all(not node["local_observations"] for node in report.tree["nodes"].values())
    assert await run_scholartree(TOPIC, llm_client=InterruptedMock(), **options) == report
    with pytest.raises(ValueError, match="different topic"):
        await run_scholartree("another topic", llm_client=mock, **options)


@pytest.mark.asyncio
async def test_step_budget_finalizes_all_active_nodes(bus):
    report = await run_scholartree(
        TOPIC,
        llm_client=ScriptedMockLLMClient(),
        tool_bus=bus,
        max_steps=2,
    )
    assert report.citations
    assert all(node["status"] != "exploring" for node in report.tree["nodes"].values())
    assert all(not node["local_observations"] for node in report.tree["nodes"].values())


async def _run_checkpointed_graph(tmp_path, bus, model, **options):
    database = str(tmp_path / "loops.sqlite")
    thread_id = "loops"
    report = await run_scholartree(
        "Review of experimental methods",
        llm_client=model,
        tool_bus=bus,
        checkpoint_db=database,
        thread_id=thread_id,
        **options,
    )
    async with AsyncSqliteSaver.from_conn_string(database) as saver:
        app = build_scholartree_graph(model, bus).compile(checkpointer=saver)
        snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    assert snapshot.next == ()
    assert snapshot.values["trace_events"] == report.trace_events
    return report, snapshot.values


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["dedup", "identical", "retry_success", "retry_empty"])
async def test_reflect_tree_dedups_cross_branch_overlap_and_backtracks_empty_branch(
    scenario, bus, monkeypatch, tmp_path
):
    attempts = {"N0.1": 0, "N0.2": 0}
    reconcile = bus.call_tool

    async def tools(name, args):
        if name != "hybrid_search_fulltext":
            return await reconcile(name, args)
        query = args["query"]
        if query == "N0.1:1":
            papers = ["a", "b", "c", "d"]
        elif scenario == "dedup":
            papers = ["a", "b", "c", "e"]
        elif scenario == "identical":
            papers = ["a", "b", "c", "d"]
        elif scenario == "retry_success" and query == "N0.2:2":
            papers = ["e"]
        else:
            papers = []
        return [{**HIT, "paper_id": paper, "chunk_id": f"{paper}-chunk"} for paper in papers]

    def complete(messages):
        system = messages[0]["content"]
        if system.startswith("Bottom-up synthesis"):
            return "Evidence from the active branches."
        if system.startswith("Traceable survey writer"):
            return (
                "# Review\n\n## Findings\n\nThe retrieved studies document experimental "
                "methods and their evaluation protocols [1].\n\n## Limitations\n\n"
                "The reported evidence supports comparison within the observed settings [1]."
            )
        node = json.loads(messages[-1]["content"])
        nid = node["node_id"]
        if nid == "N0":
            return {
                "action_type": "SplitSubTopics", "reasoning": "Explore both branches.",
                "sub_topics": ["Methods", "Evaluations"],
            }
        if scenario == "retry_empty":
            assert "Global index blackboard" not in system  # Dedicated controller stays unchanged.
        if not node["local_observations"]:
            attempts[nid] += 1
            if attempts[nid] == 2:
                assert node["summary_h"] == "" and "Remaining tool calls: 1" in system
                if scenario == "retry_success":
                    assert "Backtrack retry for N0.2 (Evaluations)" in system
            return call(f"{nid}:{attempts[nid]}")
        hits = node["local_observations"][0]["result"]
        if not hits:
            return {"action_type": "Abort", "reasoning": "No hits", "abort_reason": "No evidence"}
        return {
            "action_type": "ConfirmLeaf", "reasoning": "Summarize evidence.",
            "summary_h": "Evidence-backed findings.",
            "extracted_evidence": [
                {
                    "paper_id": hit["paper_id"],
                    "source_chunk_id": hit["chunk_id"],
                    "claim": "Finding",
                }
                for hit in hits
            ],
        }

    monkeypatch.setattr(bus, "call_tool", tools)
    model = ScriptedMockLLMClient(complete)
    report, state = await _run_checkpointed_graph(
        tmp_path, bus, model, max_tool_calls_per_node=1, max_backtracks=1, max_steps=8,
        controller_llm_client=model if scenario == "retry_empty" else None,
    )
    tree = HETTree.model_validate(report.tree)
    first, second = tree.nodes["N0.1"], tree.nodes["N0.2"]
    blackboard = state["blackboard"]
    (reflection,) = [event for event in report.trace_events if event["type"] == "tree_reflected"]
    assert reflection["prompt_tokens"] == reflection["completion_tokens"] == 0
    assert first.status == "leaf_confirmed" and {item.paper_id for item in first.evidence_e} == {
        "a", "b", "c", "d"
    }
    if scenario in {"dedup", "identical"}:
        assert state["backtrack_count"] == 0 and attempts == {"N0.1": 1, "N0.2": 1}
        (warning,) = blackboard["overlap_warnings"]
        assert "N0.1 and N0.2" in warning
        assert reflection["action"] == "dedup" and reflection["overlap_count"] == 1
        assert reflection["reopened"] == [] and second.status == "leaf_confirmed"
        expected = {"e"} if scenario == "dedup" else {"a", "b", "c", "d"}
        assert {item.paper_id for item in second.evidence_e} == expected
        assert state["total_tool_calls"] == 3
    else:
        assert state["backtrack_count"] == 1 and attempts == {"N0.1": 1, "N0.2": 2}
        assert state["step_count"] == 5 < state["max_steps"]
        assert blackboard["reopened_nodes"] == reflection["reopened"] == ["N0.2"]
        assert "Backtrack retry for N0.2" in blackboard["notes"][0]
        assert reflection["action"] == "backtrack" and reflection["overlap_count"] == 0
        assert state["total_tool_calls"] == 4 and second.tool_calls_count == 1
        if scenario == "retry_success":
            assert second.status == "leaf_confirmed"
            assert [e.paper_id for e in second.evidence_e] == ["e"]
        else:
            assert second.status == "aborted" and not second.evidence_e


@pytest.mark.asyncio
@pytest.mark.parametrize(("repair", "critic"), [(True, False), (False, False), (False, True)])
async def test_verify_report_triggers_single_bounded_revision_when_quality_fails(
    repair, critic, bus, monkeypatch, tmp_path
):
    reconcile = bus.call_tool
    drafts = []
    events = []
    critic_calls = []
    weak_draft = "# Review\n\nThe study reports a result."
    good_draft = (
        "# Review\n\n## Findings\n\nThe experiment reports accuracy on the EvalBench "
        "benchmark and describes a controlled evaluation protocol [1].\n\n## Limitations\n\n"
        "The reported measurement is specific to the evaluated method and setting [1]."
    )

    async def tools(name, args):
        if name == "hybrid_search_fulltext":
            return [HIT]
        return await reconcile(name, args)

    def complete(messages):
        system = messages[0]["content"]
        context = json.loads(messages[-1]["content"])
        if system.startswith("HET controller"):
            if not context["local_observations"]:
                return call("benchmark evaluation")
            return leaf(metric_table={"benchmark": "EvalBench", "method": "Model", "accuracy": 95})
        if system.startswith("Survey critic."):
            critic_calls.append(context)
            return {"verdict": "pass"}
        assert system.startswith("Traceable survey writer.")
        drafts.append(context)
        if len(drafts) == 1:
            assert "revision_feedback" not in context
            return weak_draft
        assert len(drafts) == 2 and "Revise ONLY" in system
        assert context["previous_draft"] == weak_draft
        assert len(context["revision_feedback"]) == 4
        assert any("evalbench" in issue.casefold() for issue in context["revision_feedback"])
        assert any(
            "Citation coverage is too low" in issue for issue in context["revision_feedback"]
        )
        assert context["evidence_registry"] == drafts[0]["evidence_registry"]
        assert context["reconciled_tables"] == drafts[0]["reconciled_tables"]
        return good_draft if repair else weak_draft

    monkeypatch.setattr(bus, "call_tool", tools)
    report, state = await _run_checkpointed_graph(
        tmp_path, bus, ScriptedMockLLMClient(complete), max_depth=0, max_revisions=1,
        on_event=events.append, enable_llm_critic=critic,
    )
    assert len(drafts) == 2 and state["revision_count"] == 1 and state["revision_feedback"] == []
    assert state["total_tool_calls"] == 2
    issues = evaluate_report_quality(
        report, HETTree.model_validate(report.tree), report.reconciled_tables
    )
    verified = [event for event in report.trace_events if event["type"] == "report_verified"]
    assert not critic_calls and all(event["source"] == "rules" for event in verified)
    assert verified[0]["action"] == "revise" and verified[0]["revision"] == 1
    assert verified[0]["issues"] == drafts[1]["revision_feedback"]
    assert all(event["prompt_tokens"] == event["completion_tokens"] == 0 for event in verified)
    assert report.trace_events == [event for event in events if event["type"] != "writer_chunk"]
    assert sum(event["type"] == "writer_started" for event in events) == 2
    assert sum(event["type"] == "writer_finished" for event in events) == 2
    assert report.metrics["total_tokens"] == sum(
        event["prompt_tokens"] + event["completion_tokens"] for event in report.trace_events
    )
    if repair:
        assert not issues and len(verified) == 1
        assert report.markdown.startswith(good_draft)
    else:
        assert issues and verified[1]["action"] == "max_revisions_reached"
        assert len(verified) == 2 and report.markdown.startswith(weak_draft)


_REVIEW_DRAFT = (
    "# Review\n\n## Methods\n\nThe study compares experimental methods under a "
    "controlled evaluation protocol [1].\n\n## Results\n\n"
    "The reported findings are specific to the evaluation setting [1]."
)


def _assert_trace_usage(report):
    for key in ("prompt_tokens", "completion_tokens"):
        assert report.metrics[key] == sum(event[key] for event in report.trace_events)
    assert report.metrics["total_tokens"] == (
        report.metrics["prompt_tokens"] + report.metrics["completion_tokens"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["pass", "invalid_json", "exception", "revise", "rollback"])
async def test_critic_review_and_bounded_revision(scenario, bus, monkeypatch, tmp_path):
    reviews, drafts = [], []
    issue = "Correct the reported evaluation setting."
    corrected = _REVIEW_DRAFT.replace("evaluation setting", "held-out test set")
    reconcile = bus.call_tool

    async def tools(name, args):
        if name == "hybrid_search_fulltext":
            return [HIT]
        return await reconcile(name, args)

    def complete(messages):
        system = messages[0]["content"]
        payload = json.loads(messages[-1]["content"])
        if system.startswith("HET controller"):
            return leaf() if payload["local_observations"] else call("methods")
        if system.startswith("Survey critic."):
            reviews.append(payload)
            if scenario == "invalid_json":
                return "{"
            if scenario == "exception":
                raise RuntimeError("Critic unavailable")
            if scenario == "pass":
                return {"verdict": "pass"}
            return {"verdict": "revise_writing", "issues": [issue, " ", f" {issue} "]}
        assert system.startswith("Traceable survey writer.")
        drafts.append(payload)
        if len(drafts) == 1:
            return _REVIEW_DRAFT
        return "# Truncated [999]" if scenario == "rollback" else corrected

    monkeypatch.setattr(bus, "call_tool", tools)
    report, state = await _run_checkpointed_graph(
        tmp_path, bus, ScriptedMockLLMClient(complete), enable_llm_critic=True,
        max_depth=0, max_backtracks=0, max_revisions=1,
    )
    (review,) = reviews
    assert review["draft_body"].strip() == _REVIEW_DRAFT
    assert review["evidence_registry"][0]["claim"] == "A finding"
    assert review["allow_revision"] and not review["allow_backtrack"]
    (event,) = [e for e in report.trace_events if e["type"] == "report_verified"]
    assert event["source"] == "llm_critic"
    if scenario != "exception":
        assert event["prompt_tokens"] > 0 and event["completion_tokens"] > 0
    revise = scenario in {"revise", "rollback"}
    assert state["revision_count"] == int(revise) and state["revision_feedback"] == []
    assert len(drafts) == 1 + int(revise)
    if revise:
        assert event["action"] == "revise" and event["revision"] == 1
        assert drafts[1]["revision_feedback"] == [issue]
        assert drafts[1]["previous_draft"] == _REVIEW_DRAFT
    else:
        assert event["action"] == "pass" and not event["issues"]
        assert report.trace_events[-1] == event
    expected = corrected if scenario == "revise" else _REVIEW_DRAFT
    assert report.markdown.startswith(expected + "\n\n## References")
    assert report.traceability_links["1"] == report.citations[0]
    assert report.metrics["citation_count"] == 2
    assert report.metrics["valid_citation_rate"] == report.metrics["citation_coverage"] == 1.0
    assert report.metrics["total_tool_calls"] == state["total_tool_calls"] == 2
    assert report.retrieved_papers[0]["paper_id"] == "paper"
    _assert_trace_usage(report)


@pytest.mark.asyncio
async def test_critic_reopens_only_weak_leaf_then_writes_fresh_report(bus, monkeypatch, tmp_path):
    issue = "Missing held-out evaluation evidence."
    query = "held-out experimental evaluation"
    searches, drafts, reviews = [], [], []
    reconcile = bus.call_tool

    async def tools(name, args):
        if name != "hybrid_search_fulltext":
            return await reconcile(name, args)
        searches.append(args["query"])
        paper = "new-paper" if args["query"] == query else args["query"]
        return [{**HIT, "paper_id": paper}]

    def complete(messages):
        system = messages[0]["content"]
        payload = json.loads(messages[-1]["content"])
        if system.startswith("Survey critic."):
            reviews.append(payload)
            return {
                "verdict": "backtrack_tree", "issues": [issue],
                "weak_node_ids": ["N0", "unknown", "N0.2", "N0.2"],
                "suggested_queries": [query, "", query],
            }
        if system.startswith("Bottom-up synthesis"):
            return "Summary of methods and results."
        if system.startswith("Traceable survey writer."):
            drafts.append(payload)
            if any(item["paper_id"] == "new-paper" for item in payload["evidence_registry"]):
                return _REVIEW_DRAFT + " Held-out results are now available [2]."
            return _REVIEW_DRAFT
        if payload["node_id"] == "N0":
            return {
                "action_type": "SplitSubTopics", "reasoning": "Separate methods from results.",
                "sub_topics": ["Methods", "Results"],
            }
        if not payload["local_observations"]:
            return call(query if query in system else payload["node_id"])
        hit = payload["local_observations"][0]["result"][0]
        return leaf(paper_id=hit["paper_id"])

    monkeypatch.setattr(bus, "call_tool", tools)
    report, state = await _run_checkpointed_graph(
        tmp_path, bus, ScriptedMockLLMClient(complete), enable_llm_critic=True,
        max_backtracks=1, max_revisions=0, max_tool_calls_per_node=1,
    )
    (review,) = reviews
    assert review["allow_backtrack"] and not review["allow_revision"]
    assert review["reopenable_nodes"] == ["N0.1", "N0.2"]
    assert state["backtrack_count"] == 1 and state["revision_count"] == 0
    assert sorted(searches[:2]) == ["N0.1", "N0.2"] and searches[2:] == [query]
    assert len(drafts) == 2 and all("revision_feedback" not in draft for draft in drafts)
    (event,) = [e for e in report.trace_events if e["type"] == "report_verified"]
    assert event["source"] == "llm_critic" and event["action"] == "backtrack"
    assert event["reopened"] == state["blackboard"]["reopened_nodes"] == ["N0.2"]
    assert event["suggested_queries"] == [query]
    (note,) = state["blackboard"]["notes"]
    assert issue in note and query in note
    after = report.trace_events[report.trace_events.index(event) + 1:]
    assert [e["type"] for e in after] == [
        "tool_started", "tool_finished", "node_confirmed", "aggregate_started",
        "aggregate_finished", "writer_started", "writer_finished",
    ]
    assert after[0]["node_id"] == "N0.2"
    assert "Held-out results" in report.markdown
    assert [entry.paper_id for entry in report.citations] == ["N0.1", "new-paper"]
    _assert_trace_usage(report)


@pytest.mark.asyncio
async def test_critic_sanitizes_routes_and_skips_review_without_budget():
    tree = HETTree.create_root("Topic")
    tree.abort_node("N0", "No evidence")
    report = SurveyReport(
        topic=tree.topic, tree=tree.model_dump(), markdown="a" * 17000 + "\n## References\n",
        reconciled_tables={}, citations=[], metrics={},
    )
    requests = []

    def complete(messages):
        requests.append(json.loads(messages[-1]["content"]))
        return {"verdict": "backtrack_tree", "issues": [" Fix "], "weak_node_ids": ["bad"]}

    model = ScriptedMockLLMClient(complete)
    assert await critique_survey_report(
        report, tree, {}, model, allow_backtrack=False, allow_revision=False
    ) == SurveyCritique()
    assert not requests
    assert await critique_survey_report(report, tree, {}, model) == SurveyCritique(
        verdict="revise_writing", issues=["Fix"]
    )
    assert requests[0]["reopenable_nodes"] == ["N0"]
    body = requests[0]["draft_body"]
    assert len(body) <= 16000 and "middle truncated" in body and "References" not in body
    assert await critique_survey_report(
        report, tree, {}, model, allow_revision=False
    ) == SurveyCritique()


@pytest.mark.asyncio
async def test_targeted_revision_preserves_previously_renumbered_citation_indices():
    tree = HETTree.create_root("Compare methods")
    tree.confirm_leaf(
        "N0", "Two findings", [
            EvidenceItem(claim="First", paper_id="first", source_chunk_id="first-chunk"),
            EvidenceItem(claim="Second", paper_id="second", source_chunk_id="second-chunk"),
        ],
    )
    report, _ = await write_traceable_survey(
        tree, {}, ScriptedMockLLMClient(lambda _: "Second finding [2]. First finding [1]."),
        language="zh", stream=False,
    )
    assert report.citations[0].paper_id == "second"

    def revise(messages):
        payload = json.loads(messages[-1]["content"])
        assert "Chinese (中文)" in messages[0]["content"]
        assert payload["previous_draft"] == "Second finding [1]. First finding [2]."
        assert {item["paper_id"]: item["index"] for item in payload["evidence_registry"]} == {
            "second": 1, "first": 2,
        }
        return payload["previous_draft"]

    revised, _ = await write_traceable_survey(
        tree, {}, ScriptedMockLLMClient(revise), language="zh", stream=False,
        revision_feedback=["Improve structure."], previous_markdown=report.markdown,
    )
    assert revised.markdown == report.markdown and revised.citations == report.citations


@pytest.mark.asyncio
async def test_provider_breaker_counts_exhausted_retries_and_releases_neutral_probes(monkeypatch):
    now = 0.0
    request = httpx.Request("POST", "https://example.test")
    upstream = httpx.Response(400, request=request)
    bad = BadRequestError("invalid prompt", response=upstream, body=None)
    create = AsyncMock(side_effect=bad)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("scholartree.agent.llm_client.AsyncOpenAI", lambda **kwargs: fake)
    client = OpenAICompatibleClient(api_key="test", model="test")
    monkeypatch.setattr(client._breaker, "_clock", lambda: now)
    monkeypatch.setattr(client._breaker, "_rand", lambda: 0)
    monkeypatch.setattr(client._create_completion.retry, "wait", lambda _: 0)
    messages = [{"role": "user", "content": "Hello"}]
    for _ in range(3):
        with pytest.raises(BadRequestError):
            await client.acomplete(messages)
    assert client._breaker.state == "closed"

    create.reset_mock()
    create.side_effect = APIConnectionError(request=request)
    for complete in (client.acomplete, client.astream_complete, client.acomplete):
        with pytest.raises(APIConnectionError):
            await complete(messages)
    assert client._breaker.state == "open"
    for complete in (client.acomplete, client.astream_complete):
        with pytest.raises(CircuitOpenError):
            await complete(messages)
    assert create.await_count == 12

    now += 15
    create.side_effect = bad
    with pytest.raises(BadRequestError):
        await client.astream_complete(messages)
    create.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await client.acomplete(messages)
    assert client._breaker.state == "half_open"
    create.side_effect = None
    create.return_value = SimpleNamespace(choices=[], model="test", usage=None)
    await client.acomplete(messages)
    assert client._breaker.state == "closed"


@pytest.mark.asyncio
async def test_provider_usage_is_exact_and_missing_usage_is_estimated(monkeypatch):
    usage = SimpleNamespace(prompt_tokens=17, completion_tokens=13, total_tokens=35)
    choice = SimpleNamespace(message=SimpleNamespace(content="test"))
    create = AsyncMock(
        side_effect=[
            SimpleNamespace(choices=[choice], model="provider", usage=usage),
            SimpleNamespace(choices=[choice], model="provider", usage=None),
        ]
    )
    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=AsyncMock()
    )
    monkeypatch.setattr("scholartree.agent.llm_client.AsyncOpenAI", lambda **kwargs: fake)
    client = OpenAICompatibleClient(Settings(openai_api_key="unit-test"))
    messages = [{"role": "user", "content": "A prompt"}]
    exact = await client.acomplete(messages)
    estimated = await client.acomplete(messages)
    assert (exact.prompt_tokens, exact.completion_tokens, exact.total_tokens) == (17, 13, 35)
    assert (estimated.prompt_tokens, estimated.completion_tokens, estimated.total_tokens) == (
        2,
        1,
        3,
    )
    await client.aclose()
    fake.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["usage", "compatibility", "non_streaming", "ignored_stream"])
async def test_provider_streams_visible_deltas_and_accounts_for_usage(monkeypatch, provider):
    exact_usage = {"prompt_tokens": 17, "completion_tokens": 13, "total_tokens": 35}
    metadata = {"id": "chat-1", "created": 0, "model": "resolved-model"}
    requests, deltas = [], []

    class CompletionStream(httpx.AsyncByteStream):
        def __init__(self):
            self.iterator = self.events()

        def __aiter__(self):
            return self.iterator

        async def events(self):
            for index, text in enumerate((None, "Hello", " world")):
                chunk = {
                    **metadata,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": text}}],
                }
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                assert deltas == ["Hello", " world"][:index]
            if provider == "usage":
                chunk = {**chunk, "choices": [], "usage": exact_usage}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    def request_completion(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if provider == "compatibility":
            for key in ("stream_options", "temperature", "response_format", "thinking"):
                if key in payload:
                    return httpx.Response(400, json={"error": {"message": f"Unsupported {key}"}})
        if provider in {"non_streaming", "ignored_stream"}:
            if provider == "non_streaming" and payload.get("stream"):
                return httpx.Response(400, json={"error": {"message": "Streaming is unsupported"}})
            return httpx.Response(
                200,
                json={
                    **metadata,
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "Hello world"}}
                    ],
                    "usage": exact_usage,
                },
            )
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=CompletionStream()
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(request_completion))
    monkeypatch.setattr(
        "scholartree.agent.llm_client.AsyncOpenAI",
        lambda **kwargs: AsyncOpenAI(http_client=http_client, **kwargs),
    )
    model = OpenAICompatibleClient(
        api_key="test", base_url="https://example.test/v1", model="kimi-k2"
    )
    tracked = UsageTrackingClient(model)
    try:
        response = await tracked.astream_complete(
            [{"role": "user", "content": "A prompt"}],
            on_delta=deltas.append,
            response_format=JSON_OBJECT,
        )
    finally:
        await model.aclose()
    assert response.content == "".join(deltas) == "Hello world"
    assert response.model == "resolved-model"
    assert requests[0]["stream"] is True and requests[0]["stream_options"] == {
        "include_usage": True
    }
    if provider == "compatibility":
        assert requests[-1]["stream"] is True
        assert not requests[-1].keys() & {
            "stream_options",
            "temperature",
            "response_format",
            "thinking",
        }
        assert tracked.usage == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
    else:
        assert tracked.usage == exact_usage
    if provider in {"non_streaming", "ignored_stream"}:
        assert deltas == ["Hello world"] and "stream" not in requests[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "model", "disable", "reject", "sends"),
    [
        ("https://api.moonshot.cn/v1", "other", True, None, True),
        ("https://proxy.test/v1", "Kimi-K2.6", True, "unknown field", True),
        ("https://proxy.test/v1", "kimi-thinking", True, "Invalid request", True),
        ("https://api.moonshot.cn/v1", "kimi-k2.5", False, None, False),
        ("https://other.test/v1", "other", True, None, False),
    ],
)
async def test_provider_thinking_control_and_fallback(
    monkeypatch, base_url, model, disable, reject, sends
):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))], model=model, usage=None
    )
    args = [response, response]
    if reject:
        upstream = httpx.Response(400, request=httpx.Request("POST", base_url))
        args.insert(0, BadRequestError(reject, response=upstream, body=None))
    create = AsyncMock(side_effect=args)
    monkeypatch.setattr(
        "scholartree.agent.llm_client.AsyncOpenAI",
        lambda **_: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    client = OpenAICompatibleClient(
        api_key="test", base_url=base_url, model=model, disable_thinking=disable
    )
    messages = [{"role": "user", "content": "Hello"}]
    assert (await client.acomplete(messages)).content == "OK"
    await client.acomplete(messages)
    calls = [call.kwargs for call in create.await_args_list]
    assert len(calls) == (3 if reject else 2)
    if sends:
        assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    else:
        assert "extra_body" not in calls[0]
    assert ("extra_body" in calls[-1]) == (sends and not reject)
    assert all(call["temperature"] == 0.0 for call in calls)


def test_metadata_only_hit_binds_verbatim_arxiv_evidence():
    observations = [
        {
            "result": [
                {
                    "paper_id": "2412.01234",
                    "title": "Holter monitoring",
                    "abstract": "Ambulatory recordings capture intermittent arrhythmias.",
                    "published_year": 2024,
                }
            ],
        }
    ]
    key = ("2412.01234", "2412.01234::abstract")
    chunk = observed_chunks(observations)[key]
    assert (
        chunk["content"]
        == "Holter monitoring\n\nAmbulatory recordings capture intermittent arrhythmias."
    )
    item = EvidenceItem(
        claim="Ambulatory monitoring records arrhythmias.",
        paper_id=key[0],
        source_chunk_id=key[1],
        source_quote="capture intermittent arrhythmias.",
    )
    (grounded,) = bind_evidence([item], observations)
    assert grounded.year == 2024 and grounded.paper_title == "Holter monitoring"
    assert grounded.source_quote == item.source_quote
    normalized = item.model_copy(update={"source_quote": "monitoring Ambulatory\trecordings"})
    (grounded,) = bind_evidence([normalized], observations)
    assert grounded.source_quote == "monitoring\n\nAmbulatory recordings"
    for update in ({"paper_id": "fabricated"}, {"source_chunk_id": "fabricated"}, {"claim": "  "}):
        with pytest.raises(ValueError, match="a claim and a retrieved paper/chunk pair"):
            bind_evidence([item.model_copy(update=update)], observations)


@pytest.mark.asyncio
async def test_open_domain_holter_research_is_citable_and_tracks_all_retrievals(bus, monkeypatch):
    first_id = "2412.01234"
    second_id = "2501.01234"
    denoising_query = "Holter ECG ambulatory signal denoising"
    detection_query = "Holter ECG arrhythmia detection"
    arxiv_papers = [
        {
            "paper_id": first_id if index == 0 else f"2412.{index:05d}",
            "title": f"Holter ECG study {index}",
            "year": 2024,
            "source": "arxiv",
            "content": "Ambulatory recordings capture intermittent arrhythmias.",
        }
        for index in range(9)
    ]
    detection_papers = [
        {
            **paper,
            "paper_id": second_id if index == 0 else f"2501.{index:05d}",
            "title": f"Arrhythmia detection study {index}",
        }
        for index, paper in enumerate(arxiv_papers[:8])
    ]
    papers_by_query = {denoising_query: arxiv_papers, detection_query: detection_papers}
    chunk_id = f"{first_id}::fulltext_table_2"
    quote = "| CNN | 0.89 |"
    calls = []
    reconcile = bus.call_tool

    async def tools(name, args):
        calls.append((name, args))
        if name == "search_arxiv_metadata":
            return papers_by_query[args["query"]]
        if name == "fetch_arxiv_fulltext":
            return [
                {
                    "paper_id": first_id,
                    "chunk_id": chunk_id,
                    "source": "arxiv_fulltext",
                    "chunk_type": "table",
                    "title": f"arXiv:{first_id}",
                    "content": f"| Method | F1 |\n| --- | --- |\n{quote}",
                }
            ]
        if name == "get_citation_graph":
            return {
                "paper_id": first_id,
                "title": arxiv_papers[0]["title"],
                "year": 2024,
                "references": [{"paperId": "related-study", "title": "Clinical evaluation"}],
                "citations": [],
            }
        return await reconcile(name, args)

    def model(messages):
        system = messages[0]["content"]
        if system.startswith("Bottom-up"):
            return "Holter monitoring evidence spans signal processing and detection."
        if system.startswith("Traceable survey writer"):
            return "# 动态心电图\n\n动态心电图可记录间歇性异常 [1]。检测效果需按信号质量评估 [2]。"
        assert "At depth 0, if SplitSubTopics is allowed" in system
        assert "Never pin specific paper names or acronyms into sub_topics" in system
        assert "Only when a node is already concrete" in system
        assert "fetch_arxiv_fulltext if helpful" in system
        assert "hybrid_search_fulltext only for local NLP/QA" in system
        node = json.loads(messages[-1]["content"])
        if node["node_id"] == "N0":
            return {
                "action_type": "SplitSubTopics",
                "reasoning": "Explore two technical areas.",
                "sub_topics": ["长时程信号去噪", "心律失常检测"],
                "summary_h": "信号预处理与心律失常检测。",
            }
        assert node["parent_summary"] == "信号预处理与心律失常检测。"
        denoising = node["node_id"] == "N0.1"
        if not node["local_observations"]:
            return {
                "action_type": "ToolCall",
                "reasoning": "Look up ambulatory ECG studies.",
                "tool_name": "search_arxiv_metadata",
                "tool_args": {
                    "query": denoising_query if denoising else detection_query,
                    "max_results": 12 if denoising else 8,
                },
            }
        if not denoising:
            return {
                "action_type": "ConfirmLeaf",
                "reasoning": "Summarize the abstract evidence.",
                "summary_h": "动态心电图可记录间歇性心律失常。",
                "extracted_evidence": [
                    {
                        "claim": node["sub_topic"],
                        "paper_id": second_id,
                        "source_chunk_id": f"{second_id}::abstract",
                        "source_quote": detection_papers[0]["content"],
                    }
                ],
            }
        if len(node["local_observations"]) == 1:
            return {
                "action_type": "ToolCall",
                "reasoning": "Find related studies.",
                "tool_name": "get_citation_graph",
                "tool_args": {"paper_id": first_id},
            }
        if not any(o["tool_name"] == "fetch_arxiv_fulltext" for o in node["local_observations"]):
            return {
                "action_type": "ToolCall",
                "reasoning": "Check the benchmark table.",
                "tool_name": "fetch_arxiv_fulltext",
                "tool_args": {"paper_id": first_id, "query": "Held-out F1"},
            }
        return {
            "action_type": "ConfirmLeaf",
            "reasoning": "Summarize the retrieved table.",
            "summary_h": "动态心电图可记录间歇性心律失常。",
            "extracted_evidence": [
                {
                    "claim": node["sub_topic"],
                    "paper_id": first_id,
                    "source_chunk_id": chunk_id,
                    "source_quote": quote,
                    "metric_table": {"benchmark": "Holter ECG", "method": "CNN", "F1": 0.89},
                }
            ],
        }

    monkeypatch.setattr(bus, "call_tool", tools)
    events = []
    report = await run_scholartree(
        "动态心电图的心律失常检测",
        language="zh",
        llm_client=ScriptedMockLLMClient(model),
        tool_bus=bus,
        on_event=events.append,
    )
    assert len(report.tree["nodes"]) == 3 and report.metrics["valid_citation_rate"] == 1.0
    assert report.metrics["citation_count"] == 2
    first, second = report.citations
    assert (first.node_id, first.source_chunk_id, first.source_quote) == ("N0.1", chunk_id, quote)
    assert first.paper_title == arxiv_papers[0]["title"] and first.year == 2024
    assert (second.node_id, second.paper_id) == ("N0.2", second_id)
    assert second.source_quote == detection_papers[0]["content"]
    (table,) = report.reconciled_tables["tables"]
    assert table["rows"][0]["F1"] == 0.89
    assert sorted(args["query"] for name, args in calls if name == "search_arxiv_metadata") == (
        sorted(papers_by_query)
    )
    assert [args["paper_id"] for name, args in calls if name == "fetch_arxiv_fulltext"] == [
        first_id
    ]
    assert report.trace_events == [event for event in events if event["type"] != "writer_chunk"]
    assert any(event["type"] == "writer_chunk" for event in events)
    hits = next(
        event
        for event in events
        if event["type"] == "tool_finished" and event["tool_args"].get("query") == denoising_query
    )
    assert hits["hits_count"] == len(arxiv_papers) and len(hits["papers"]) == 8
    recovered = {paper["paper_id"]: paper for paper in report.retrieved_papers}
    assert len(recovered) == len(arxiv_papers) + len(detection_papers) + 1
    assert recovered[first_id]["node_ids"] == ["N0.1"]
    assert recovered[second_id]["node_ids"] == ["N0.2"]
    assert set(recovered[first_id]["sources"]) == {"arxiv", "semantic_scholar", "arxiv_fulltext"}
    assert recovered["s2:related-study"]["node_ids"] == ["N0.1"]


def test_parse_json_strips_closed_think_blocks_and_fences():
    assert parse_json('<think>reasoning\nstep</think>\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<THINK>brief</THINK>{"action_type": "ConfirmLeaf"}') == {
        "action_type": "ConfirmLeaf"
    }
    with pytest.raises(json.JSONDecodeError):
        parse_json("<think>truncated reasoning without closing tag")
