import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from openai import AsyncOpenAI, BadRequestError

from scholartree.agent.bottom_up_aggregator import aggregate_tree
from scholartree.agent.graph import build_scholartree_graph, run_scholartree
from scholartree.agent.het_controller import (
    HETController,
    InvalidAction,
    TrajectoryRecorder,
    bind_evidence,
    fallback_action,
    observed_chunks,
    parse_json,
    validate_action,
)
from scholartree.agent.llm_client import (
    JSON_OBJECT,
    OpenAICompatibleClient,
    ScriptedMockLLMClient,
    UsageTrackingClient,
)
from scholartree.agent.top_down_explorer import explore_frontier_step
from scholartree.agent.traceable_writer import write_traceable_survey
from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.models.het import EvidenceItem, HETTree

TOPIC = "Compare LLM coding agents on SWE-bench Verified and token cost"
HIT = {"paper_id": "paper", "chunk_id": "chunk", "title": "Title", "content": "A real quote."}


@pytest.fixture
def bus(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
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
    tree.nodes["N0"].summary_h = "parent compressed"
    first, second = tree.split_node("N0", ["first", "second"])
    first.summary_h = "sibling compressed"
    tree.record_observation(first.node_id, "tool", {}, "PRIVATE RAW SIBLING")
    tree.record_observation(second.node_id, "tool", {}, "OWN RAW")
    controller = HETController(ScriptedMockLLMClient(), [])
    _, user = controller.build_messages(tree, second.node_id)
    context = json.loads(user["content"])
    assert context == tree.get_isolated_context(second.node_id)
    assert context["parent_summary"] == "parent compressed"
    assert context["prev_sibling_summary"] == "sibling compressed"
    assert "OWN RAW" in user["content"]
    assert "PRIVATE RAW SIBLING" not in user["content"]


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
        assert "choosing max_results adaptively (6–8 for narrow sub-questions, 10–15" in system
        node = json.loads(messages[-1]["content"])
        if node["node_id"] == "N0":
            assert "Let the topic and evidence determine how many children to open" in system
            return {
                "action_type": "SplitSubTopics",
                "reasoning": "Explore two technical areas.",
                "sub_topics": ["长时程信号去噪", "心律失常检测"],
                "summary_h": "信号预处理与心律失常检测。",
            }
        assert "combining search_arxiv_metadata" in system
        assert "hybrid_search_fulltext" in system and "fetch_arxiv_fulltext" in system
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
