"""Build focused ShareGPT preference pairs from training trajectories."""

import argparse
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from scholartree.agent.het_controller import (
    RETRY_PREFIX,
    TrajectoryRecord,
    _query_identity,
    json_text,
)
from scholartree.models.het import ControllerAction

if __package__:
    from .prepare_sft_dpo import _COLUMNS, _TAGS, _jsonl, _message, _write_json
else:
    from prepare_sft_dpo import _COLUMNS, _TAGS, _jsonl, _message, _write_json

_HIT_METADATA = ("paper_id", "chunk_id", "title", "year", "source", "score", "error")
_HIT_TEXT = ("abstract", "content", "text", "snippet")
_DEFAULT_MAX_OBS_TEXT_CHARS = 120
_DEFAULT_MAX_QUOTE_CHARS = 120
_DEFAULT_MAX_SUMMARY_CHARS = 600
_DEFAULT_MAX_REASONING_CHARS = 240
_VERBOSE_QUOTE_CHARS = 900
_SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*(?=\s|$)|[。！？]+[”’）】]*""")
_NO_TOOL_CALLS = re.compile(r"\bRemaining tool calls: 0\b")
_NO_SPLIT_SLOTS = re.compile(r"\bSplit slots: 0\b")
_SEARCH_TOOLS = ("hybrid_search_fulltext", "search_arxiv_metadata")
_CATEGORIES = (
    "real_failure",
    "excessive_tool_calls",
    "duplicate_query",
    "confirm_leaf_quality",
    "constraint_preservation",
)


def _base_user_prompt(raw_user_prompt: str) -> str:
    return raw_user_prompt.split(f"\n\n{RETRY_PREFIX}", 1)[0]


def _observation_excerpt(text: str, quotes: list[str], limit: int) -> str:
    if len(text) <= limit:
        return text
    suffix = "..."[:limit]
    width = limit - len(suffix)
    # Keep a cited verbatim quote visible even when it occurs deep in a passage.
    start = 0
    for quote in quotes:
        offset = text.find(quote)
        if 0 <= offset and 0 < len(quote) <= width:
            start = min(offset, len(text) - width)
            break
    return text[start : start + width] + suffix


def _compact_hit(
    hit: dict[str, Any], quotes: dict[tuple[str, str], list[str]], limit: int
) -> dict[str, Any]:
    compact = {key: hit[key] for key in _HIT_METADATA if key in hit}
    authors = hit.get("authors")
    if isinstance(authors, list):
        compact["authors"] = authors[:3]
    paper_id, chunk_id = hit.get("paper_id"), hit.get("chunk_id")
    if isinstance(paper_id, str) and not chunk_id and hit.get("source") != "arxiv_fulltext":
        chunk_id = f"{paper_id}::abstract"
    excerpts = (
        quotes.get((paper_id, chunk_id), [])
        if isinstance(paper_id, str) and isinstance(chunk_id, str)
        else []
    )
    for key in _HIT_TEXT:
        if key in hit:
            value = hit[key]
            compact[key] = (
                _observation_excerpt(value, excerpts, limit) if isinstance(value, str) else value
            )
    return compact


def _compact_result(
    result: Any,
    cited_papers: set[str],
    quotes: dict[tuple[str, str], list[str]],
    limit: int,
) -> Any:
    if isinstance(result, dict):
        return _compact_hit(result, quotes, limit)
    if not isinstance(result, list) or not all(isinstance(hit, dict) for hit in result):
        return result

    hits = []
    seen_chunks = set()
    kept_uncited = False
    for hit in result:
        paper_id = hit.get("paper_id")
        if isinstance(paper_id, str) and paper_id in cited_papers:
            chunk_id = hit.get("chunk_id")
            key = (paper_id, chunk_id if isinstance(chunk_id, str) else None)
            if key in seen_chunks:
                continue
            seen_chunks.add(key)
        elif not kept_uncited:
            kept_uncited = True
        else:
            continue
        hits.append(_compact_hit(hit, quotes, limit))
    return hits


def compact_user_prompt(
    raw_user_prompt: str,
    chosen_action: dict[str, Any],
    max_obs_text_chars: int = _DEFAULT_MAX_OBS_TEXT_CHARS,
) -> str:
    """Shrink retrieval results while preserving context and tool arguments."""
    ctx = json.loads(_base_user_prompt(raw_user_prompt))
    if not isinstance(ctx, dict):
        raise ValueError("The controller user prompt must contain a JSON object.")
    observations = ctx.get("local_observations")
    if isinstance(observations, list):
        quotes = defaultdict(list)
        for evidence in chosen_action.get("extracted_evidence") or []:
            key = (evidence["paper_id"], evidence["source_chunk_id"])
            quotes[key].append(evidence.get("source_quote", ""))
        cited_papers = {paper_id for paper_id, _ in quotes}
        for obs in observations:
            if isinstance(obs, dict) and "result" in obs:
                obs["result"] = _compact_result(
                    obs["result"], cited_papers, quotes, max_obs_text_chars
                )
    return json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))


def _trim_prose(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    stripped = text.lstrip()
    if len(stripped) <= limit:
        return stripped.rstrip() or text[:limit]

    sentence_end = max(
        (
            match.end()
            for match in _SENTENCE_END.finditer(stripped, 0, limit + 1)
            if match.end() <= limit
        ),
        default=0,
    )
    if sentence_end:
        return stripped[:sentence_end]

    prefix = stripped[:limit]
    if stripped[limit].isspace() or prefix[-1].isspace():
        return prefix.rstrip()
    return prefix.rsplit(maxsplit=1)[0]


def compact_confirm_leaf(
    action: dict[str, Any],
    max_quote_chars: int = _DEFAULT_MAX_QUOTE_CHARS,
    *,
    max_summary_chars: int = _DEFAULT_MAX_SUMMARY_CHARS,
    max_reasoning_chars: int = _DEFAULT_MAX_REASONING_CHARS,
) -> dict[str, Any]:
    """Validate an action and shorten ConfirmLeaf prose, evidence, and quotes."""
    if min(max_summary_chars, max_reasoning_chars) < 1:
        raise ValueError("Summary and reasoning limits must be positive.")
    validated = ControllerAction.model_validate(action)
    if validated.action_type == "ConfirmLeaf":
        assert validated.summary_h is not None
        validated.summary_h = _trim_prose(validated.summary_h, max_summary_chars)
        validated.reasoning = _trim_prose(validated.reasoning, max_reasoning_chars)
        validated.extracted_evidence = validated.extracted_evidence[:3]
        for evidence in validated.extracted_evidence:
            if len(evidence.source_quote) > max_quote_chars and max_quote_chars > 0:
                evidence.source_quote = _trim_prose(evidence.source_quote, max_quote_chars)
    normalized = validated.model_dump(mode="json", exclude_defaults=True)
    for source, evidence in zip(
        action.get("extracted_evidence", []), normalized.get("extracted_evidence", [])
    ):
        # EvidenceItem generates a random ID when absent. It is optional in action JSON.
        if "evidence_id" not in source:
            evidence.pop("evidence_id", None)
    return normalized


@dataclass
class _Choice:
    system: str
    user: str
    action: dict[str, Any]
    chosen: str
    sub_topic: str
    observations: list[Any]

    def prior_calls(self) -> list[tuple[str, dict[str, Any]]]:
        calls = []
        for obs in self.observations:
            if isinstance(obs, dict):
                name, args = obs.get("tool_name"), obs.get("tool_args")
                if isinstance(name, str) and name.strip() and isinstance(args, dict):
                    calls.append((name, args))
        return calls


@dataclass
class _Pairs:
    rows: list[dict[str, Any]] = field(default_factory=list)
    seen: set[tuple[str, str, str, str]] = field(default_factory=set)
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_CATEGORIES, 0))

    def add(self, category: str, choice: _Choice, rejected: str) -> bool:
        key = (choice.system, choice.user, choice.chosen, rejected)
        if rejected.strip() == choice.chosen or key in self.seen:
            return False
        self.seen.add(key)
        self.counts[category] += 1
        self.rows.append(
            {
                "conversations": [
                    _message("system", choice.system),
                    _message("human", choice.user),
                ],
                "chosen": _message("gpt", choice.chosen),
                "rejected": _message("gpt", rejected),
            }
        )
        return True


def _load_choices(
    trajectories: Path,
    pairs: _Pairs,
    *,
    max_quote_chars: int,
    max_obs_text_chars: int,
    max_summary_chars: int,
    max_reasoning_chars: int,
) -> list[_Choice]:
    groups = defaultdict(list)
    for row in _jsonl(trajectories):
        record = TrajectoryRecord.model_validate(row)
        user = _base_user_prompt(record.user_prompt)
        key = (record.topic, record.node_id, record.system_prompt, user, record.decision_id)
        groups[key].append(record)

    choices = {}
    for (topic, _, system, raw_user, _), attempts in groups.items():
        accepted = []
        for record in attempts:
            if not record.is_valid or record.parsed_action is None:
                continue
            action = compact_confirm_leaf(
                record.parsed_action,
                max_quote_chars,
                max_summary_chars=max_summary_chars,
                max_reasoning_chars=max_reasoning_chars,
            )
            user = compact_user_prompt(raw_user, action, max_obs_text_chars)
            ctx = json.loads(user)
            observations = ctx.get("local_observations")
            choice = _Choice(
                system=system,
                user=user,
                action=action,
                chosen=json_text(action),
                sub_topic=ctx.get("sub_topic") or topic,
                observations=observations if isinstance(observations, list) else [],
            )
            accepted.append(choice)
            choices.setdefault((system, user, choice.chosen), choice)
        if accepted:
            for record in attempts:
                if not record.is_valid and record.error_type:
                    pairs.add("real_failure", accepted[0], record.raw_output)
    return list(choices.values())


def _tool_call(name: str, args: dict[str, Any], reasoning: str) -> str:
    return json_text(
        {"action_type": "ToolCall", "reasoning": reasoning, "tool_name": name, "tool_args": args}
    )


def _add_excessive_tool_calls(pairs: _Pairs, leaves: list[_Choice], rng: random.Random) -> None:
    priority = [choice for choice in leaves if _NO_TOOL_CALLS.search(choice.system)]
    additional = [
        choice
        for choice in leaves
        if choice.observations and not _NO_TOOL_CALLS.search(choice.system)
    ]
    rng.shuffle(additional)
    category = "excessive_tool_calls"
    for choice in [*priority, *additional]:
        if pairs.counts[category] >= 80 and not _NO_TOOL_CALLS.search(choice.system):
            break
        name = _SEARCH_TOOLS[pairs.counts[category] % len(_SEARCH_TOOLS)]
        prior = {_query_identity(tool, args) for tool, args in choice.prior_calls() if tool == name}
        query = " ".join(choice.sub_topic.split())
        while _query_identity(name, {"query": query}) in prior:
            query += " empirical evidence"
        pairs.add(
            category,
            choice,
            _tool_call(name, {"query": query}, "Need more literature to verify details."),
        )


def _add_duplicate_queries(pairs: _Pairs, choices: list[_Choice], rng: random.Random) -> None:
    candidates = [c for c in choices if c.action["action_type"] in {"ConfirmLeaf", "ToolCall"}]
    rng.shuffle(candidates)
    category = "duplicate_query"
    for choice in candidates:
        if pairs.counts[category] >= 65:
            break
        prior = choice.prior_calls()
        rng.shuffle(prior)
        action = choice.action
        chosen_call = (action.get("tool_name"), action.get("tool_args", {}))
        for name, args in prior:
            if (name, args) == chosen_call:
                continue
            rejected = _tool_call(name, args, "Repeat the lookup to verify the findings.")
            if pairs.add(category, choice, rejected):
                break


def _truncated_leaf(action: dict[str, Any]) -> str:
    verbose = action.copy()
    evidence = verbose.pop("extracted_evidence", [])
    source_quote = evidence[0].get("source_quote") if evidence else None
    quote = source_quote or action["summary_h"]
    repeats = ceil(_VERBOSE_QUOTE_CHARS / (len(quote) + 1))
    verbose_quote = ((quote + " ") * repeats)[:_VERBOSE_QUOTE_CHARS]
    if evidence:
        item = evidence[0].copy()
        item.pop("source_quote", None)
        verbose["extracted_evidence"] = [{**item, "source_quote": verbose_quote}]
        closing = 4  # Quote, evidence object, evidence list, and action object.
    else:
        verbose.pop("summary_h")
        verbose["summary_h"] = verbose_quote
        closing = 2  # Quote and action object.
    return json.dumps(verbose, ensure_ascii=False, separators=(",", ":"))[:-closing]


def _ungrounded_leaf(action: dict[str, Any], *, omit_evidence: bool) -> str:
    evidence = action.get("extracted_evidence", [])
    if omit_evidence and evidence:
        return json_text({**action, "extracted_evidence": []})
    fabricated = {
        **(evidence[0] if evidence else {"claim": action["summary_h"]}),
        "paper_id": "9999.99999",
        "source_chunk_id": "fabricated_chunk_0",
    }
    return json_text({**action, "extracted_evidence": [fabricated, *evidence[1:]]})


def _add_leaf_quality(pairs: _Pairs, leaves: list[_Choice], rng: random.Random) -> None:
    sampled = rng.sample(leaves, min(40, len(leaves)))
    truncated_count = (len(sampled) + 1) // 2
    for choice in sampled[:truncated_count]:
        pairs.add("confirm_leaf_quality", choice, _truncated_leaf(choice.action))
    for index, choice in enumerate(sampled[truncated_count:]):
        rejected = _ungrounded_leaf(choice.action, omit_evidence=index % 2 == 1)
        pairs.add("confirm_leaf_quality", choice, rejected)


def _add_constraints(pairs: _Pairs, choices: list[_Choice], rng: random.Random) -> None:
    splits = [c for c in choices if c.action["action_type"] == "SplitSubTopics"]
    slotless = [
        choice
        for choice in choices
        if choice.action["action_type"] == "ToolCall" and _NO_SPLIT_SLOTS.search(choice.system)
    ]
    for choice in rng.sample(splits, min(20, len(splits))):
        rejected = {**choice.action, "sub_topics": choice.action["sub_topics"][:1]}
        pairs.add("constraint_preservation", choice, json_text(rejected))
    for choice in rng.sample(slotless, min(20, len(slotless))):
        rejected = {
            "action_type": "SplitSubTopics",
            "reasoning": "Separate the research into two directions.",
            "sub_topics": [f"{choice.sub_topic}: methods", f"{choice.sub_topic}: evaluation"],
        }
        pairs.add("constraint_preservation", choice, json_text(rejected))


def _length_stats(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int | float]]:
    lengths: dict[str, list[int]] = {
        key: [] for key in ("system", "user", "chosen", "rejected", "total")
    }
    for row in rows:
        system, user = row["conversations"]
        values = [len(msg["value"]) for msg in (system, user, row["chosen"], row["rejected"])]
        for key, length in zip(lengths, [*values, sum(values)], strict=True):
            lengths[key].append(length)
    stats = {}
    for key, values in lengths.items():
        values.sort()
        stats[key] = {
            "min": values[0] if values else 0,
            "median": median(values) if values else 0,
            "p95": values[ceil(0.95 * len(values)) - 1] if values else 0,
            "max": values[-1] if values else 0,
        }
    return stats


def build_dpo_v2(
    trajectories: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    max_quote_chars: int = _DEFAULT_MAX_QUOTE_CHARS,
    max_obs_text_chars: int = _DEFAULT_MAX_OBS_TEXT_CHARS,
    max_summary_chars: int = _DEFAULT_MAX_SUMMARY_CHARS,
    max_reasoning_chars: int = _DEFAULT_MAX_REASONING_CHARS,
) -> dict[str, Any]:
    """Write training pairs, LLaMA-Factory registration, and aggregate stats."""
    if min(max_quote_chars, max_obs_text_chars) < 0:
        raise ValueError("Quote and observation limits must be non-negative.")
    if min(max_summary_chars, max_reasoning_chars) < 1:
        raise ValueError("Summary and reasoning limits must be positive.")
    rng = random.Random(seed)
    pairs = _Pairs()
    choices = _load_choices(
        trajectories,
        pairs,
        max_quote_chars=max_quote_chars,
        max_obs_text_chars=max_obs_text_chars,
        max_summary_chars=max_summary_chars,
        max_reasoning_chars=max_reasoning_chars,
    )
    leaves = [choice for choice in choices if choice.action["action_type"] == "ConfirmLeaf"]
    _add_excessive_tool_calls(pairs, leaves, rng)
    _add_duplicate_queries(pairs, choices, rng)
    _add_leaf_quality(pairs, leaves, rng)
    _add_constraints(pairs, choices, rng)
    rng.shuffle(pairs.rows)

    filename = "dpo_v2_train.json"
    stats = {
        "total": len(pairs.rows),
        "category_counts": pairs.counts,
        "char_lengths": _length_stats(pairs.rows),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / filename, pairs.rows)
    _write_json(
        output_dir / "dataset_info.json",
        {
            "scholartree_dpo_v2": {
                "file_name": filename,
                "formatting": "sharegpt",
                "ranking": True,
                "columns": {**_COLUMNS, "chosen": "chosen", "rejected": "rejected"},
                "tags": _TAGS,
            }
        },
    )
    _write_json(output_dir / "dpo_v2_stats.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-quote-chars", type=int, default=_DEFAULT_MAX_QUOTE_CHARS)
    parser.add_argument("--max-obs-text-chars", type=int, default=_DEFAULT_MAX_OBS_TEXT_CHARS)
    parser.add_argument("--max-summary-chars", type=int, default=_DEFAULT_MAX_SUMMARY_CHARS)
    parser.add_argument("--max-reasoning-chars", type=int, default=_DEFAULT_MAX_REASONING_CHARS)
    args = parser.parse_args()
    stats = build_dpo_v2(
        args.trajectories,
        args.output_dir,
        seed=args.seed,
        max_quote_chars=args.max_quote_chars,
        max_obs_text_chars=args.max_obs_text_chars,
        max_summary_chars=args.max_summary_chars,
        max_reasoning_chars=args.max_reasoning_chars,
    )
    print(f"{'Category':<24} {'Pairs':>5}")
    for category, count in stats["category_counts"].items():
        print(f"{category:<24} {count:>5}")
    print(f"{'Total':<24} {stats['total']:>5}")
    print(f"P95 total characters per pair {stats['char_lengths']['total']['p95']:,}")


if __name__ == "__main__":
    main()
