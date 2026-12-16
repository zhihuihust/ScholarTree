import re

import pytest
from pydantic import ValidationError

from scholartree.config import Settings
from scholartree.models import ControllerAction, EvidenceItem, HETNode, HETTree


def evidence(**overrides):
    return EvidenceItem(
        **{
            "claim": "Agentless resolved 96 issues.",
            "paper_id": "2407.01489",
            "source_chunk_id": "2407.01489::table_1",
            "metric_table": {"benchmark": "SWE-bench Lite", "score": 32.0},
            **overrides,
        }
    )


def test_evidence_defaults_and_strict_validation():
    first = evidence(metric_table={})
    second = evidence(metric_table={})
    assert re.fullmatch(r"ev_[0-9a-f]{8}", first.evidence_id)
    assert first.evidence_id != second.evidence_id
    assert first.paper_title == first.source_quote == ""
    assert first.year is None
    first.metric_table["score"] = 1
    assert second.metric_table == {}
    with pytest.raises(ValidationError):
        evidence(year="2024")
    with pytest.raises(ValidationError):
        HETNode(node_id="N0", sub_topic="Topic", status="done")
    with pytest.raises(ValidationError):
        HETNode(node_id="N0", sub_topic="Topic", extra_field=True)


@pytest.mark.parametrize(
    ("action_type", "valid", "invalid"),
    [
        ("ToolCall", {"tool_name": "hybrid_search_fulltext"}, {"tool_name": "  "}),
        ("SplitSubTopics", {"sub_topics": ["A", "B"]}, {"sub_topics": ["A", "  "]}),
        ("ConfirmLeaf", {"summary_h": "Found evidence."}, {"summary_h": ""}),
        ("Abort", {"abort_reason": "Budget exhausted"}, {"abort_reason": "\n "}),
    ],
)
def test_controller_requires_action_specific_fields(action_type, valid, invalid):
    assert ControllerAction(action_type=action_type, reasoning="Reason", **valid)
    for kwargs in ({}, invalid):
        with pytest.raises(ValidationError, match=action_type):
            ControllerAction(action_type=action_type, reasoning="Reason", **kwargs)


def test_controller_split_scopes_are_optional_and_match_topics():
    split = {"action_type": "SplitSubTopics", "reasoning": "Reason", "sub_topics": ["A", "B"]}
    assert ControllerAction.model_validate(split).sub_topic_scopes == []
    scopes = ["core", "focused"]
    assert (
        ControllerAction.model_validate({**split, "sub_topic_scopes": scopes}).sub_topic_scopes
        == scopes
    )
    with pytest.raises(ValidationError, match="sub_topic_scopes must match"):
        ControllerAction.model_validate({**split, "sub_topic_scopes": ["focused"]})


def test_split_assigns_branch_scopes_and_defaults_to_core():
    tree = HETTree.create_root("Topic")
    with pytest.raises(ValueError, match="scopes must match"):
        tree.split_node(tree.root_id, ["A", "B"], scopes=["focused"])
    assert len(tree.nodes) == 1 and tree.nodes[tree.root_id].status == "exploring"
    core, focused = tree.split_node(tree.root_id, ["A", "B"], scopes=["core", "focused"])
    assert core.branch_scope == "core" and focused.branch_scope == "focused"
    assert all(child.branch_scope == "core" for child in tree.split_node(core.node_id, ["C", "D"]))


def test_hierarchical_edges_and_isolated_context_release():
    tree = HETTree.create_root("Software repair")
    root = tree.nodes["N0"]
    assert root.sub_topic == tree.topic and root.depth == 0
    root.summary_h = "Parent summary"
    tree.record_observation("N0", "plan", {}, "parent raw")
    left, right = tree.split_node("N0", ["Agentless", "SWE-agent"])
    assert root.status == "split"
    assert root.children_ids == ["N0.1", "N0.2"]
    assert root.local_observations == []
    assert left.prev_sibling_id is None
    assert right.prev_sibling_id == left.node_id
    assert left.parent_id == right.parent_id == "N0"
    assert left.depth == right.depth == 1

    payload = {"hits": ["right raw"]}
    args = {"filters": ["right only"]}
    tree.record_observation(right.node_id, "search", args, payload, tokens=19)
    tree.record_observation(left.node_id, "search", {}, "left raw", tokens=3)
    payload["hits"].append("mutated")
    args["filters"].clear()
    context = tree.get_isolated_context(right.node_id)
    assert context == {
        "node_id": "N0.2",
        "sub_topic": "SWE-agent",
        "depth": 1,
        "summary_h": "",
        "parent_summary": "Parent summary",
        "prev_sibling_summary": "",
        "local_observations": [
            {
                "tool_name": "search",
                "tool_args": {"filters": ["right only"]},
                "result": {"hits": ["right raw"]},
            }
        ],
    }
    context["local_observations"].clear()
    assert len(right.local_observations) == 1
    assert right.tool_calls_count == 1 and right.token_usage == 19

    item = evidence()
    confirmed = tree.confirm_leaf(left.node_id, "Left finding", [item])
    item.metric_table["score"] = 50
    assert confirmed.status == "leaf_confirmed"
    assert confirmed.evidence_e[0].metric_table["score"] == 32.0
    assert confirmed.local_observations == []
    assert tree.get_isolated_context(right.node_id)["prev_sibling_summary"] == "Left finding"

    aborted = tree.abort_node(right.node_id, "Budget\n exhausted")
    assert aborted.status == "aborted"
    assert aborted.summary_h == "Aborted: Budget exhausted"
    assert aborted.local_observations == []
    assert HETTree.model_validate_json(tree.model_dump_json()) == tree


def test_nested_splits_and_invalid_transitions():
    tree = HETTree.create_root("Topic")
    with pytest.raises(ValueError):
        tree.split_node(tree.root_id, ["Only one"])
    assert tree.nodes[tree.root_id].status == "exploring"
    left, _ = tree.split_node(tree.root_id, ["Left", "Right"])
    first, second = tree.split_node(left.node_id, ["A", "B"])
    assert (first.node_id, first.parent_id, first.depth) == ("N0.1.1", left.node_id, 2)
    assert second.prev_sibling_id == first.node_id
    with pytest.raises(ValueError, match="split"):
        tree.split_node(left.node_id, ["A", "B"])
    with pytest.raises(ValueError, match="tokens"):
        tree.record_observation(first.node_id, "test", {}, {}, tokens=-1)
    with pytest.raises(ValueError, match="summary_h"):
        tree.confirm_leaf(first.node_id, " ", [])
    assert first.tool_calls_count == 0 and first.status == "exploring"
    tree.confirm_leaf(first.node_id, "Confirmed", [])
    with pytest.raises(ValueError, match="leaf_confirmed"):
        tree.record_observation(first.node_id, "test", {}, {})
    with pytest.raises(ValueError, match="leaf_confirmed"):
        tree.abort_node(first.node_id, "Too late")


def test_citation_registry_keeps_all_evidence_and_paper_aliases():
    tree = HETTree.create_root("Topic")
    left, right = tree.split_node("N0", ["A", "B"])
    aggregate = evidence(evidence_id="ev_aggregate", paper_id="aggregate")
    tree.nodes["N0"].evidence_e.append(aggregate)
    first = evidence(evidence_id="ev_first")
    second = evidence(evidence_id="ev_second", claim="A separate finding")
    tree.confirm_leaf(left.node_id, "Findings", [first, second])
    right.evidence_e.append(evidence(evidence_id="ev_unconfirmed"))
    registry = tree.get_citation_registry()
    assert registry == {
        "ev_aggregate": aggregate,
        "aggregate": aggregate,
        "ev_first": first,
        "ev_second": second,
        first.paper_id: first,
    }
    registry["ev_first"].metric_table.clear()
    assert tree.get_citation_registry()["ev_first"].metric_table


def test_settings_dotenv_and_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_MODEL", "INDEX_DIR", "OPENAI_API_KEY", "EMBEDDING_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_MODEL=dotenv-model\nINDEX_DIR=custom/index\nOPENAI_API_KEY=fake\nUNKNOWN=ignored\n",
        encoding="utf-8",
    )
    assert Settings().llm_model == "dotenv-model"
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    settings = Settings()
    assert settings.llm_model == "environment-model"
    assert settings.index_dir.as_posix() == "custom/index"
    assert settings.openai_api_key.get_secret_value() == "fake"
    assert settings.embedding_backend == "tfidf"
    monkeypatch.setenv("EMBEDDING_BACKEND", "invalid")
    with pytest.raises(ValidationError):
        Settings()
