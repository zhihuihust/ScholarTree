"""Export controller trajectories and optional xLAM examples for LLaMA-Factory."""

import argparse
import json
import shutil
from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from scholartree.agent.het_controller import RETRY_PREFIX, TrajectoryRecord, json_text
from scholartree.models.het import ControllerAction

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_XLAM = "Salesforce/xlam-function-calling-60k"
_COLUMNS = {"messages": "conversations"}
_TAGS = {
    "role_tag": "from",
    "content_tag": "value",
    "user_tag": "human",
    "assistant_tag": "gpt",
    "system_tag": "system",
}
_REQUIRED_ACTION_FIELD = {
    "ToolCall": "tool_name",
    "SplitSubTopics": "sub_topics",
    "ConfirmLeaf": "summary_h",
    "Abort": "abort_reason",
}


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}, line {number}: {error.msg}") from error


def _message(role: str, value: str) -> dict[str, str]:
    return {"from": role, "value": value}


def _trajectory_examples(
    records: Iterable[TrajectoryRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = defaultdict(list)
    for record in records:
        base_user = record.user_prompt.split(f"\n\n{RETRY_PREFIX}", 1)[0]
        key = (record.topic, record.node_id, record.system_prompt, base_user, record.decision_id)
        groups[key].append(record)

    sft, dpo = [], []
    seen_sft, seen_dpo = set(), set()
    for (_, _, system, user, _), attempts in groups.items():
        prefix = [_message("system", system), _message("human", user)]
        accepted = [
            ControllerAction.model_validate(record.parsed_action)
            for record in attempts
            if record.is_valid and record.parsed_action is not None
        ]
        for action in accepted:
            answer = json_text(action.model_dump(mode="json", exclude_defaults=True))
            sft_key = (system, user, answer)
            if sft_key not in seen_sft:
                sft.append({"conversations": [*prefix, _message("gpt", answer)]})
                seen_sft.add(sft_key)
        if not accepted:
            continue
        chosen = json_text(accepted[0].model_dump(mode="json", exclude_defaults=True))
        for record in attempts:
            rejected = record.raw_output
            if record.is_valid or not record.error_type or rejected.strip() == chosen:
                continue
            pair_key = (system, user, chosen, rejected)
            if pair_key not in seen_dpo:
                dpo.append(
                    {
                        "conversations": prefix,
                        "chosen": _message("gpt", chosen),
                        "rejected": _message("gpt", rejected),
                    }
                )
                seen_dpo.add(pair_key)
    return sft, dpo


def _synthetic_preferences(sft: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    pairs = []
    for example in islice(sft, limit):
        *prompt, chosen = example["conversations"]
        incomplete = json.loads(chosen["value"])
        del incomplete[_REQUIRED_ACTION_FIELD[incomplete["action_type"]]]
        pairs.append(
            {
                "conversations": prompt,
                "chosen": chosen,
                "rejected": _message("gpt", json_text(incomplete)),
            }
        )
    return pairs


def _xlam_records(path: Path | None) -> Iterable[dict[str, Any]]:
    if path:
        if path.suffix.lower() == ".jsonl":
            return _jsonl(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("The xLAM JSON file must contain an array of records.")
        return data
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ValueError("Install the ml extra to stream xLAM, or supply --xlam-file.") from error
    return load_dataset(_XLAM, split="train", streaming=True)


def _xlam_example(record: dict[str, Any]) -> dict[str, Any]:
    tools = record["tools"]
    calls = record["answers"]
    if isinstance(tools, str):
        tools = json.loads(tools)
    if isinstance(calls, str):
        calls = json.loads(calls)
    if not isinstance(tools, list) or not isinstance(calls, list):
        raise ValueError("An xLAM record requires tools and answers arrays.")
    return {
        "conversations": [
            _message(
                "system",
                "Return the requested tool calls as a JSON array. "
                f"Available tools: {json_text(tools)}",
            ),
            _message("human", record["query"]),
            _message("gpt", json_text(calls)),
        ]
    }


def _write_json(path: Path, records: Any) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_datasets(
    trajectories: Path,
    output_dir: Path,
    *,
    xlam_file: Path | None = None,
    xlam_limit: int | None = None,
    fallback_dpo_pairs: int = 0,
) -> dict[str, int]:
    if (xlam_limit is not None and xlam_limit < 0) or fallback_dpo_pairs < 0:
        raise ValueError("xlam_limit and fallback_dpo_pairs must be non-negative.")
    records = (TrajectoryRecord.model_validate(row) for row in _jsonl(trajectories))
    sft, dpo = _trajectory_examples(records)
    synthetic_count = 0
    if not dpo and fallback_dpo_pairs:
        dpo = _synthetic_preferences(sft, fallback_dpo_pairs)
        synthetic_count = len(dpo)
    if (xlam_file is not None or xlam_limit) and xlam_limit != 0:
        sources = _xlam_records(xlam_file)
        sft.extend(_xlam_example(row) for row in islice(sources, xlam_limit))

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "sft_train.json", sft)
    _write_json(output_dir / "dpo_train.json", dpo)
    _write_json(
        output_dir / "dataset_info.json",
        {
            "scholartree_sft": {
                "file_name": "sft_train.json",
                "formatting": "sharegpt",
                "columns": _COLUMNS,
                "tags": _TAGS,
            },
            "scholartree_dpo": {
                "file_name": "dpo_train.json",
                "formatting": "sharegpt",
                "ranking": True,
                "columns": {**_COLUMNS, "chosen": "chosen", "rejected": "rejected"},
                "tags": _TAGS,
            },
        },
    )
    configs = output_dir / "configs"
    configs.mkdir(exist_ok=True)
    for stage in ("sft", "dpo"):
        name = f"llama_factory_qwen3_8b_{stage}.yaml"
        if (_CONFIGS / name).resolve() != (configs / name).resolve():
            shutil.copyfile(_CONFIGS / name, configs / name)
    counts = {"sft": len(sft), "dpo": len(dpo)}
    if synthetic_count:
        counts["synthetic_dpo"] = synthetic_count
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--xlam-file", type=Path, help="Local xLAM JSON or JSONL file")
    parser.add_argument("--xlam-limit", type=int, help="Cap local records or stream this many")
    parser.add_argument(
        "--fallback-dpo-pairs",
        type=int,
        default=0,
        help="If no real pairs exist, generate up to N schema-rejection pairs from HET actions",
    )
    args = parser.parse_args()
    counts = prepare_datasets(
        args.trajectories,
        args.output_dir,
        xlam_file=args.xlam_file,
        xlam_limit=args.xlam_limit,
        fallback_dpo_pairs=args.fallback_dpo_pairs,
    )
    print(f"Wrote {counts['sft']} SFT examples and {counts['dpo']} DPO pairs to {args.output_dir}")
    if not counts["dpo"]:
        print("DPO needs a logged invalid action and a valid action for the same decision.")
    elif counts.get("synthetic_dpo"):
        print(f"DPO fallback used {counts['synthetic_dpo']} synthetic schema rejections.")


if __name__ == "__main__":
    main()
