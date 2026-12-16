import json
from pathlib import Path
from typing import Any

from scholartree.agent.het_controller import RETRY_PREFIX, TrajectoryRecord
from scholartree.models.het import ControllerAction
from scripts.build_dpo_v2 import build_dpo_v2, compact_confirm_leaf, compact_user_prompt


def test_compact_user_prompt_preserves_calls_and_cited_hits() -> None:
    quote = "The method improves retrieval on the test collection."
    long_passage = "Irrelevant details. " * 100 + quote
    cited = {
        "paper_id": "1234.56789",
        "chunk_id": "results",
        "content": long_passage,
        "authors": ["A", "B", "C", "D"],
        "year": 2025,
        "ignored_corpus_payload": long_passage,
    }
    other_chunk = {**cited, "chunk_id": "methods"}
    distractors = [
        {"paper_id": f"distractor-{i}", "chunk_id": "abstract", "abstract": long_passage}
        for i in range(4)
    ]
    tool_args = {"query": "  multilingual 检索  ", "filters": {"years": [2024, 2025]}}
    ctx = {
        "node_id": "N0.1",
        "sub_topic": "Multilingual retrieval",
        "parent_summary": "Preserve this context.",
        "prev_sibling_summary": "Preserve this too.",
        "summary_h": "",
        "depth": 1,
        "local_observations": [
            {
                "tool_name": "hybrid_search_fulltext",
                "tool_args": tool_args,
                "result": [*distractors, cited, cited, other_chunk],
            },
            {
                "tool_name": "search_arxiv_metadata",
                "tool_args": {"query": "retrieval"},
                "result": {"text": long_passage, "snippet": long_passage, "error": "timeout"},
            },
        ],
    }
    action = {
        "extracted_evidence": [
            {"paper_id": cited["paper_id"], "source_chunk_id": "results", "source_quote": quote}
        ]
    }
    raw = json.dumps(ctx, ensure_ascii=False) + f"\n\n{RETRY_PREFIX}Try again."
    compacted = compact_user_prompt(raw, action)
    output = json.loads(compacted)

    assert len(compacted) < len(raw) // 4
    for key in ctx.keys() - {"local_observations"}:
        assert output[key] == ctx[key]
    for original, compact in zip(
        ctx["local_observations"], output["local_observations"], strict=True
    ):
        assert compact["tool_name"] == original["tool_name"]
        assert compact["tool_args"] == original["tool_args"]

    search, metadata = output["local_observations"]
    assert [(hit["paper_id"], hit["chunk_id"]) for hit in search["result"]] == [
        ("distractor-0", "abstract"),
        ("1234.56789", "results"),
        ("1234.56789", "methods"),
    ]
    first_cited = search["result"][1]
    assert first_cited["authors"] == ["A", "B", "C"]
    assert first_cited["year"] == 2025
    assert quote in first_cited["content"]
    assert "ignored_corpus_payload" not in first_cited
    assert metadata["result"]["error"] == "timeout"
    for text in (first_cited["content"], metadata["result"]["text"], metadata["result"]["snippet"]):
        assert len(text) == 120 and text.endswith("...")


def test_compact_confirm_leaf_is_deterministic_and_preserves_quote_prefixes() -> None:
    summary_sentence = "Reported results support the finding."
    complete_summary = " ".join([summary_sentence] * 14)
    complete_reasoning = " ".join(["verified evidence"] * 13)
    action = {
        "action_type": "ConfirmLeaf",
        "reasoning": (complete_reasoning + " ") * 2,
        "summary_h": complete_summary + " " + "Further results support this interpretation " * 5,
        "extracted_evidence": [
            {
                "paper_id": f"paper-{i}",
                "source_chunk_id": "results",
                "claim": "The paper reports a measurable improvement.",
                "source_quote": "The method improves retrieval. " * 20,
            }
            for i in range(6)
        ],
    }
    compact = compact_confirm_leaf(action)
    assert compact == compact_confirm_leaf(action)
    normalized = ControllerAction.model_validate(compact)
    assert normalized.summary_h == complete_summary
    assert normalized.reasoning == complete_reasoning
    assert [item.paper_id for item in normalized.extracted_evidence] == [
        "paper-0", "paper-1", "paper-2"
    ]
    for item, original in zip(normalized.extracted_evidence, action["extracted_evidence"]):
        assert 0 < len(item.source_quote) <= 120
        assert original["source_quote"].startswith(item.source_quote)
    assert len(action["extracted_evidence"]) == 6


def test_compact_confirm_leaf_supports_small_prose_limits() -> None:
    action = {"action_type": "ConfirmLeaf", "reasoning": "Verified", "summary_h": "  Results"}
    compact = compact_confirm_leaf(action, max_summary_chars=1, max_reasoning_chars=2)
    normalized = ControllerAction.model_validate(compact)
    assert normalized.summary_h == "R"
    assert normalized.reasoning == "Ve"


def _record(
    index: int, action: dict[str, Any], *, tool_calls_left: int, slots: int, observed: bool = True
) -> TrajectoryRecord:
    sub_topic = f"Evidence retrieval {index}"
    observations = [
        {
            "tool_name": "hybrid_search_fulltext",
            "tool_args": {"query": f"previous query {index}", "top_k": 4},
            "result": [{"paper_id": "1234.56789", "chunk_id": "a", "content": "Evidence."}],
        }
    ]
    return TrajectoryRecord(
        timestamp="2026-12-07T10:00:00+00:00",
        topic="Evidence retrieval",
        node_id=f"N0.{index}",
        depth=1,
        system_prompt=f"Split slots: {slots}. Remaining tool calls: {tool_calls_left}.\n  Schema  ",
        user_prompt=json.dumps(
            {
                "node_id": f"N0.{index}",
                "sub_topic": sub_topic,
                "local_observations": observations if observed else [],
            }
        ),
        raw_output=json.dumps(action),
        parsed_action=action,
        is_valid=True,
        error_type=None,
        token_usage=25,
        decision_id=str(index),
    )


def test_build_dpo_v2_exports_all_five_categories(tmp_path: Path) -> None:
    leaf = {
        "action_type": "ConfirmLeaf",
        "reasoning": "Evidence is sufficient. " * 20,
        "summary_h": "The retrieved study reports an improvement. " * 20,
        "extracted_evidence": [
            {
                "paper_id": "1234.56789",
                "source_chunk_id": "a",
                "claim": "The study reports an improvement.",
                "source_quote": "Evidence.",
            }
        ],
    }
    leaves = [_record(i, leaf, tool_calls_left=i, slots=0) for i in range(4)]
    failure = leaves[0].model_copy(
        update={"is_valid": False, "error_type": "json_parse_error", "raw_output": "{"}
    )
    unrelated = failure.model_copy(update={"decision_id": "other", "raw_output": "unmatched"})
    leaves[0].user_prompt += f"\n\n{RETRY_PREFIX}Close the action object."
    split = _record(
        4,
        {"action_type": "SplitSubTopics", "reasoning": "Split.", "sub_topics": ["A", "B"]},
        tool_calls_left=2,
        slots=2,
        observed=False,
    )
    tool = _record(
        5,
        {
            "action_type": "ToolCall",
            "reasoning": "Look for a new paper.",
            "tool_name": "search_arxiv_metadata",
            "tool_args": {"query": "new query", "max_results": 6},
        },
        tool_calls_left=1,
        slots=0,
    )
    log = tmp_path / "train.jsonl"
    records = [failure, failure, unrelated, *leaves, split, tool]
    log.write_text("\n".join(record.model_dump_json() for record in records), encoding="utf-8")

    output_dir = tmp_path / "export"
    repeat_dir = tmp_path / "repeat"
    stats = build_dpo_v2(log, output_dir)
    assert stats == build_dpo_v2(log, repeat_dir)
    for name in ("dpo_v2_train.json", "dataset_info.json", "dpo_v2_stats.json"):
        assert (output_dir / name).read_bytes() == (repeat_dir / name).read_bytes()

    rows = json.loads((output_dir / "dpo_v2_train.json").read_text(encoding="utf-8"))
    assert stats["total"] == len(rows) == 16
    assert stats["category_counts"] == {
        "real_failure": 1,
        "excessive_tool_calls": 4,
        "duplicate_query": 5,
        "confirm_leaf_quality": 4,
        "constraint_preservation": 2,
    }
    assert stats == json.loads((output_dir / "dpo_v2_stats.json").read_text(encoding="utf-8"))

    originals = {record.node_id: record for record in [*leaves, split, tool]}
    seen = set()
    malformed_leaves = []
    ungrounded_leaves = []
    duplicate_rejections = 0
    rejected_split_sizes = []
    for row in rows:
        assert row.keys() == {"conversations", "chosen", "rejected"}
        system, user = row["conversations"]
        assert [msg["from"] for msg in (system, user, row["chosen"], row["rejected"])] == [
            "system", "human", "gpt", "gpt"
        ]
        ctx = json.loads(user["value"])
        assert system["value"] == originals[ctx["node_id"]].system_prompt
        chosen = ControllerAction.model_validate_json(row["chosen"]["value"])
        if chosen.action_type == "ConfirmLeaf":
            assert chosen.summary_h and len(chosen.summary_h) <= 600
            assert 0 < len(chosen.reasoning) <= 240
        rejected = row["rejected"]["value"]
        key = (system["value"], user["value"], row["chosen"]["value"], rejected)
        assert key not in seen
        seen.add(key)
        assert row["chosen"]["value"] != rejected
        assert rejected != unrelated.raw_output

        if rejected == failure.raw_output:
            continue
        try:
            action = json.loads(rejected)
        except json.JSONDecodeError:
            assert chosen.action_type == "ConfirmLeaf"
            repaired = json.loads(rejected + '"}]}')
            assert repaired["action_type"] == "ConfirmLeaf"
            assert len(repaired["extracted_evidence"][0]["source_quote"]) == 900
            malformed_leaves.append(rejected)
            continue

        if action["action_type"] == "ToolCall" and action["reasoning"].startswith("Repeat"):
            call = ctx["local_observations"][0]
            assert (action["tool_name"], action["tool_args"]) == (
                call["tool_name"], call["tool_args"]
            )
            duplicate_rejections += 1
        elif action["action_type"] == "ConfirmLeaf":
            ungrounded_leaves.append(action["extracted_evidence"])
        elif action["action_type"] == "SplitSubTopics":
            rejected_split_sizes.append(len(action["sub_topics"]))
            if len(action["sub_topics"]) == 2:
                assert "Split slots: 0" in system["value"]
    assert len(malformed_leaves) == 2
    assert len(ungrounded_leaves) == 2
    assert [] in ungrounded_leaves
    fabricated = next(evidence[0] for evidence in ungrounded_leaves if evidence)
    assert (fabricated["paper_id"], fabricated["source_chunk_id"]) == (
        "9999.99999", "fabricated_chunk_0"
    )
    assert duplicate_rejections == 5
    assert sorted(rejected_split_sizes) == [1, 2]

    info = json.loads((output_dir / "dataset_info.json").read_text(encoding="utf-8"))
    assert info == {
        "scholartree_dpo_v2": {
            "file_name": "dpo_v2_train.json",
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {"messages": "conversations", "chosen": "chosen", "rejected": "rejected"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "system_tag": "system",
            },
        }
    }
