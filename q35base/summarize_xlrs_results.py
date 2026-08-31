#!/usr/bin/env python3
"""Summarize an XLRS JSONL result file with coverage and category accuracy."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_latest_records(path: Path) -> tuple[dict[int, dict[str, Any]], int, int]:
    latest: dict[int, dict[str, Any]] = {}
    valid_lines = 0
    invalid_lines = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                position = int(record["dataset_position"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                invalid_lines += 1
                continue
            latest[position] = record
            valid_lines += 1
    return latest, valid_lines, invalid_lines


def main() -> None:
    args = parse_args()
    records, valid_lines, invalid_lines = load_latest_records(args.input)
    expected_positions: set[int] | None = None
    selection: dict[str, Any] | None = None
    if args.selection_manifest:
        selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
        expected_positions = {int(value) for value in selection["dataset_positions"]}

    statuses = Counter(str(record.get("status", "missing")) for record in records.values())
    ok = [record for record in records.values() if record.get("status") == "ok"]
    scored = [record for record in ok if isinstance(record.get("correct"), bool)]
    parsed = [record for record in ok if record.get("prediction") is not None]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in ok:
        by_category[str(record.get("category", "unknown"))].append(record)

    category_metrics = {}
    for category, values in sorted(by_category.items()):
        category_scored = [value for value in values if isinstance(value.get("correct"), bool)]
        correct = sum(value["correct"] for value in category_scored)
        category_metrics[category] = {
            "ok": len(values),
            "parsed_predictions": sum(
                value.get("prediction") is not None for value in values
            ),
            "scored": len(category_scored),
            "correct": correct,
            "accuracy": correct / len(values) if values else None,
            "parsed_accuracy": (
                correct / len(category_scored) if category_scored else None
            ),
        }

    missing_positions = (
        sorted(expected_positions - set(records)) if expected_positions is not None else []
    )
    unexpected_positions = (
        sorted(set(records) - expected_positions) if expected_positions is not None else []
    )
    correct = sum(record["correct"] for record in scored)
    accuracy_denominator = (
        len(expected_positions) if expected_positions is not None else len(records)
    )
    metrics = {
        "input": str(args.input.resolve()),
        "selection_manifest": (
            str(args.selection_manifest.resolve()) if args.selection_manifest else None
        ),
        "selection": selection.get("selection") if selection else None,
        "expected_samples": len(expected_positions) if expected_positions is not None else None,
        "jsonl_valid_lines": valid_lines,
        "jsonl_invalid_lines": invalid_lines,
        "unique_positions": len(records),
        "duplicate_lines": valid_lines - len(records),
        "statuses": dict(sorted(statuses.items())),
        "ok": len(ok),
        "parsed_predictions": len(parsed),
        "unparsed_predictions": len(ok) - len(parsed),
        "scored": len(scored),
        "correct": correct,
        "accuracy_denominator": accuracy_denominator,
        "accuracy": correct / accuracy_denominator if accuracy_denominator else None,
        "parsed_accuracy": correct / len(scored) if scored else None,
        "elapsed_seconds_sum": sum(float(record.get("elapsed_seconds", 0)) for record in ok),
        "missing_count": len(missing_positions),
        "missing_positions": missing_positions,
        "unexpected_count": len(unexpected_positions),
        "unexpected_positions": unexpected_positions,
        "categories": category_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
