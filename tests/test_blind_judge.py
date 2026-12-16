import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from scholartree.agent.llm_client import Messages, ScriptedMockLLMClient
from scripts.run_blind_judge import (
    MAX_SURVEY_CHARS,
    PAIRS,
    POINTWISE_PROMPT,
    SYSTEMS,
    Credentials,
    Judge,
    PairwiseVote,
    PointwiseScore,
    Topic,
    compare_votes,
    evaluate,
    markdown_report,
    resolve_credentials,
    summarize_pair,
    truncate_survey,
)

RUBRIC_RESPONSE = {
    "coverage_breadth": 8.5,
    "structural_rigor": 7,
    "comparative_depth": 6.5,
    "citation_faithfulness": 9,
    "brief_rationale": "Strong citation discipline. Quantitative comparisons could be deeper.",
}
MOCK_CREDENTIALS = Credentials("mock-secret", "https://example.invalid", "mock-judge")


@pytest.mark.asyncio
async def test_pointwise_parses_wrapped_json_retries_and_computes_mean(tmp_path: Path) -> None:
    responses = iter([
        "no JSON",
        json.dumps({**RUBRIC_RESPONSE, "coverage_breadth": 11}),
        "<think>private reasoning</think>\n```json\n"
        + json.dumps({**RUBRIC_RESPONSE, "overall": 10})
        + "\n```",
    ])
    client = ScriptedMockLLMClient(lambda messages: next(responses))
    judge = Judge(client, MOCK_CREDENTIALS, tmp_path, concurrency=1, resume=False)
    score = await judge.request(
        "pointwise-eval_001-flat",
        POINTWISE_PROMPT,
        {"topic": "Survey topic", "survey": "Survey body"},
        PointwiseScore,
    )

    assert score.model_dump() == {**RUBRIC_RESPONSE, "overall": 7.75}
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1


@pytest.mark.parametrize("value", [0.5, 10.5, 6.25, 6.500000001, "8", True, float("nan")])
def test_pointwise_rejects_invalid_scores(value: float | str | bool) -> None:
    with pytest.raises(ValidationError):
        PointwiseScore.model_validate({**RUBRIC_RESPONSE, "coverage_breadth": value})


def test_swapped_pairwise_votes_map_back_to_systems() -> None:
    votes = [
        ("A", "B", "het_api", True),  # Both choose left.
        ("B", "A", "flat", True),  # Both choose right.
        ("A", "A", "tie", False),  # Both choose the first position.
        ("tie", "B", "tie", False),  # One tie and one left vote.
        ("tie", "tie", "tie", True),  # Both call an explicit tie.
    ]
    topics = []
    for index, (forward, reverse, winner, agrees) in enumerate(votes):
        topic = compare_votes(
            f"eval_{index + 1:03d}",
            "het_api",
            "flat",
            PairwiseVote.model_validate({"winner": forward, "reason": "Evidence."}),
            PairwiseVote.model_validate({"winner": reverse, "reason": "Evidence."}),
        )
        assert topic.consistent_winner == winner
        assert topic.position_consistent is agrees
        topics.append(topic)

    summary = summarize_pair("het_api", "flat", topics)
    assert summary.consistent_left_wins == summary.consistent_right_wins == 1
    assert summary.ties_or_inconsistent == 3
    assert summary.position_consistency_rate == 0.6
    with pytest.raises(ValidationError):
        PairwiseVote.model_validate({"winner": "C", "reason": "Evidence."})


@pytest.mark.parametrize("heading", ["## References", "## 参考文献"])
def test_truncation_preserves_head_and_references(heading: str) -> None:
    head = "# Topic\nOpening discussion.\n"
    references = f"\n{heading}\n[1] First paper\n[2] Last paper\n"
    markdown = head + "Middle discussion.\n" * 2000 + references

    excerpt = truncate_survey(markdown)

    assert len(excerpt) == MAX_SURVEY_CHARS
    assert excerpt.startswith(head)
    assert excerpt.endswith(references[1:])
    assert "survey text omitted" in excerpt
    assert truncate_survey(head + references) == head + references


@pytest.mark.asyncio
async def test_evaluation_blinds_and_swaps_prompts_and_resumes_from_cache(tmp_path: Path) -> None:
    surveys = {system: f"Survey text {index}" for index, system in enumerate(SYSTEMS)}
    topic = Topic("eval_001", "Shared question", "private domain", "en", surveys)
    pointwise_prompts: list[dict[str, str]] = []
    pairwise_prompts: list[dict[str, str]] = []

    async def respond(messages: Messages) -> dict[str, str | float]:
        assert all(
            label not in message["content"]
            for message in messages
            for label in SYSTEMS.values()
        )
        prompt = json.loads(messages[1]["content"])
        if "survey" in prompt:
            pointwise_prompts.append(prompt)
            return RUBRIC_RESPONSE
        pairwise_prompts.append(prompt)
        return {"winner": "tie", "reason": "Similar evidence."}

    client = ScriptedMockLLMClient(respond)
    judge = Judge(client, MOCK_CREDENTIALS, tmp_path, concurrency=2, resume=False)
    results = await evaluate([topic], judge)

    assert pointwise_prompts == [
        {"topic": topic.topic, "survey": text} for text in surveys.values()
    ]
    assert len(pairwise_prompts) == 2 * len(PAIRS)
    for left, right in PAIRS:
        for a, b in [(left, right), (right, left)]:
            expected = {"topic": topic.topic, "Candidate A": surveys[a], "Candidate B": surveys[b]}
            assert expected in pairwise_prompts
    assert all(pair.position_consistency_rate == 1.0 for pair in results.pairwise_summary)
    assert results.pointwise_summary["orpo_final"]["overall"] == 7.75
    assert "100.0%" in markdown_report(results)

    client = ScriptedMockLLMClient(lambda messages: pytest.fail("Unexpected uncached request"))
    judge = Judge(client, MOCK_CREDENTIALS, tmp_path, concurrency=2, resume=True)
    assert await evaluate([topic], judge) == results


def test_credentials_fall_back_to_sqlite_and_allow_overrides(tmp_path, monkeypatch) -> None:
    database = tmp_path / "web_app.sqlite"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE api_settings (base_url TEXT, model TEXT, api_key TEXT)")
        db.execute(
            "INSERT INTO api_settings VALUES (?, ?, ?)",
            ("https://api.deepseek.com", "saved-model", "saved-test-secret"),
        )

    assert resolve_credentials(model=None, base_url=None, database=database) == Credentials(
        "saved-test-secret", "https://api.deepseek.com", "deepseek-chat"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "env-test-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example.invalid")
    assert resolve_credentials(
        model="other-model", base_url="https://override.example.invalid", database=database
    ) == Credentials("env-test-secret", "https://override.example.invalid", "other-model")
