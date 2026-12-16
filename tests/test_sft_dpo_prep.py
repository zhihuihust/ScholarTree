import json
from pathlib import Path

import pytest
import yaml

from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import ScriptedMockLLMClient
from scholartree.mcp_server.client import MCPToolBus
from scripts.prepare_sft_dpo import prepare_datasets


@pytest.mark.asyncio
async def test_record_and_export_sharegpt_with_xlam(tmp_path, monkeypatch):
    log = tmp_path / "trajectories.jsonl"
    monkeypatch.setenv("TRAJECTORY_LOG_PATH", str(log))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "lexical")
    await run_scholartree(
        "Agentless and OpenHands SWE-bench Lite",
        llm_client=ScriptedMockLLMClient(simulate_invalid_action=True),
        tool_bus=MCPToolBus(mode="in_process"),
        record_trajectories=True,
        max_tool_calls_per_node=1,
    )
    xlam = tmp_path / "xlam.json"
    record = {
        "query": "Look up the weather.",
        "tools": '[{"name":"weather"}]',
        "answers": '[{"name":"weather","arguments":{"city":"Shanghai"}}]',
    }
    xlam.write_text(json.dumps([record, record]), encoding="utf-8")
    output = tmp_path / "export"
    counts = prepare_datasets(log, output, xlam_file=xlam, xlam_limit=1)
    sft = json.loads((output / "sft_train.json").read_text())
    dpo = json.loads((output / "dpo_train.json").read_text())
    assert counts == {"sft": len(sft), "dpo": 1}
    assert len(sft) > 1
    assert [msg["from"] for msg in sft[0]["conversations"]] == ["system", "human", "gpt"]
    assert sft[-1]["conversations"][1]["value"] == record["query"]
    chosen = dpo[0]["chosen"]
    assert chosen["from"] == dpo[0]["rejected"]["from"] == "gpt"
    assert json.loads(chosen["value"])["action_type"] == "SplitSubTopics"
    assert "Schema correction" not in dpo[0]["conversations"][1]["value"]
    metadata = json.loads((output / "dataset_info.json").read_text())
    assert metadata["scholartree_dpo"]["ranking"] is True
    assert metadata["scholartree_dpo"]["columns"]["chosen"] == "chosen"
    for stage in ("sft", "dpo"):
        name = f"llama_factory_qwen3_8b_{stage}.yaml"
        config = yaml.safe_load((output / "configs" / name).read_text())
        assert config == yaml.safe_load((Path("configs") / name).read_text())
        assert config["stage"] == stage
        assert config["dataset"] == f"scholartree_{stage}"
        assert config["model_name_or_path"] == "Qwen/Qwen3-8B"
        assert config["lora_rank"] == 16 and config["lora_alpha"] == 32
        assert config["bf16"] is True


def test_preference_pairs_never_cross_decision_or_evidence_context(tmp_path):
    log = tmp_path / "records.jsonl"
    base = {
        "timestamp": "2026-12-07T10:00:00+00:00",
        "topic": "topic",
        "node_id": "N0",
        "depth": 0,
        "system_prompt": "system",
        "token_usage": 1,
        "user_prompt": "prompt",
    }
    action = {"action_type": "Abort", "reasoning": "No evidence.", "abort_reason": "No hits."}
    invalid = {
        **base,
        "decision_id": "1",
        "raw_output": "INVALID",
        "parsed_action": None,
        "is_valid": False,
        "error_type": "json_parse_error",
    }
    valid = {
        **base,
        "decision_id": "2",
        "raw_output": json.dumps(action),
        "parsed_action": action,
        "is_valid": True,
        "error_type": None,
    }
    log.write_text("\n".join(json.dumps(record) for record in [invalid, valid]), encoding="utf-8")
    assert prepare_datasets(log, tmp_path / "first") == {"sft": 1, "dpo": 0}
    valid["decision_id"] = "1"
    valid["user_prompt"] = "different observations"
    log.write_text("\n".join(json.dumps(record) for record in [invalid, valid]), encoding="utf-8")
    assert prepare_datasets(log, tmp_path / "second") == {"sft": 1, "dpo": 0}
