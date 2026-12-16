import importlib
import json
from pathlib import Path

import pytest

from scholartree.agent.llm_client import ScriptedMockLLMClient
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.mcp_server.client import MCPToolBus
from scripts.run_eval import DEFAULT_TOPICS, evaluate, markdown_report


@pytest.fixture
def bus(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "lexical")
    return MCPToolBus(mode="in_process")


@pytest.mark.asyncio
async def test_flat_resends_raw_tool_outputs_on_every_following_llm_turn(bus):
    requests = []
    mock = ScriptedMockLLMClient()

    async def observe(messages):
        requests.append(list(messages))
        return (await mock.acomplete(messages)).content

    result = await run_flat_baseline(
        DEFAULT_TOPICS[0],
        llm_client=ScriptedMockLLMClient(observe),
        tool_bus=bus,
    )
    assert len(requests) == 8
    observations = [
        [message for message in request if message["content"].startswith("MCP observation:\n")]
        for request in requests
    ]
    assert [len(entries) for entries in observations] == [0, 1, 2, 3, 4, 5, 6, 6]
    assert observations[1][0] == observations[-1][0]
    raw_hit = json.loads(observations[-1][0]["content"].split("\n", 1)[1])["result"][0]
    assert raw_hit["content"] and raw_hit["chunk_id"]
    assert result["messages_count"] == len(requests[-1]) + 1
    assert result["metrics"]["valid_citation_rate"] == 1.0
    assert result["metrics"]["total_tool_calls"] == 7


@pytest.mark.asyncio
async def test_ablation_matches_the_same_search_requests_and_reports_reduction(bus, monkeypatch):
    searches = []
    real_call = bus.call_tool

    async def log_search(name, args):
        if name == "hybrid_search_fulltext":
            searches.append((args["query"], args["top_k"]))
        return await real_call(name, args)

    monkeypatch.setattr(bus, "call_tool", log_search)
    evaluation = await evaluate(
        DEFAULT_TOPICS[:2],
        llm_client=ScriptedMockLLMClient(),
        tool_bus=bus,
    )
    assert len(searches) == 24
    assert evaluation["token_reduction_pct"] > 0
    for index, row in enumerate(evaluation["results"]):
        start = index * 12
        assert sorted(searches[start : start + 6]) == sorted(searches[start + 6 : start + 12])
        flat, het = (row[mode]["metrics"] for mode in ("flat", "het"))
        assert len(row["flat"]["citations"]) == len(row["het"]["citations"])
        assert het["prompt_tokens"] < flat["prompt_tokens"]
        assert het["valid_citation_rate"] == flat["valid_citation_rate"] == 1.0
        assert het["total_tool_calls"] == flat["total_tool_calls"] == 7
    for label in ("Avg Tokens", "Token Reduction %", "Avg Tool Calls", "Citation Coverage"):
        assert label in markdown_report(evaluation)


def test_streamlit_module_import_and_offline_demo(bus):
    from streamlit.testing.v1 import AppTest

    module = importlib.import_module("app.streamlit_app")
    app = AppTest.from_file(str(Path(module.__file__)), default_timeout=15).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.tabs) == 2
    assert any(select.label == "Select a numbered citation" for select in app.selectbox)
    assert any(metric.label == "Token savings" for metric in app.metric)
