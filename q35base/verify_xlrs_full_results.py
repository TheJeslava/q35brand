#!/usr/bin/env python3
"""Verify the two XLRS phases and write combined end-to-end metrics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from summarize_xlrs_results import load_latest_records


HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
EXPECTED_ROWS = 3080
EXPECTED_CONTEXT_LENGTH = 16384
EXPECTED_IMAGE_SIZE = [1024, 1024]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--first", default=RUNS / "xlrs-qwen35-full-650.jsonl", type=Path
    )
    parser.add_argument(
        "--first-manifest",
        default=RUNS / "xlrs-qwen35-full-650.selection.json",
        type=Path,
    )
    parser.add_argument(
        "--remaining",
        default=RUNS / "xlrs-qwen35-full-remaining-2430.jsonl",
        type=Path,
    )
    parser.add_argument(
        "--remaining-manifest",
        default=RUNS / "xlrs-qwen35-full-remaining-2430.selection.json",
        type=Path,
    )
    parser.add_argument(
        "--output",
        default=RUNS / "xlrs-qwen35-full-combined.metrics.json",
        type=Path,
    )
    return parser.parse_args()


def load_positions(path: Path) -> set[int]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {int(value) for value in manifest["dataset_positions"]}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_record(position: int, record: dict[str, Any]) -> None:
    require(record.get("status") == "ok", f"position {position} is not ok")
    require(
        record.get("context_length") == EXPECTED_CONTEXT_LENGTH,
        f"position {position} has the wrong context length",
    )
    require(
        record.get("image_size") == EXPECTED_IMAGE_SIZE,
        f"position {position} has the wrong image size",
    )
    image_sizes = record.get("image_sizes")
    require(isinstance(image_sizes, list) and image_sizes, f"position {position} has no images")
    require(
        all(size == EXPECTED_IMAGE_SIZE for size in image_sizes),
        f"position {position} has a non-1024x1024 image",
    )
    require(
        record.get("image_count") == len(image_sizes),
        f"position {position} has inconsistent image metadata",
    )


def main() -> None:
    args = parse_args()
    first, first_valid, first_invalid = load_latest_records(args.first)
    remaining, remaining_valid, remaining_invalid = load_latest_records(args.remaining)
    first_expected = load_positions(args.first_manifest)
    remaining_expected = load_positions(args.remaining_manifest)

    require(first_invalid == 0 and remaining_invalid == 0, "invalid JSONL lines found")
    require(first_valid == len(first), "duplicate lines found in the 650 phase")
    require(remaining_valid == len(remaining), "duplicate lines found in the remaining phase")
    require(len(first_expected) == 650, "the first manifest does not contain 650 positions")
    require(
        len(remaining_expected) == EXPECTED_ROWS - 650,
        "the remaining manifest does not contain 2430 positions",
    )
    require(set(first) == first_expected, "the 650 result positions differ from its manifest")
    require(
        set(remaining) == remaining_expected,
        "the remaining result positions differ from its manifest",
    )
    require(not first_expected & remaining_expected, "the two phases overlap")
    require(
        first_expected | remaining_expected == set(range(EXPECTED_ROWS)),
        "the two phases do not cover positions 0..3079 exactly",
    )

    records = {**first, **remaining}
    for position, record in records.items():
        verify_record(position, record)

    scored = [record for record in records.values() if isinstance(record.get("correct"), bool)]
    parsed = [record for record in records.values() if record.get("prediction") is not None]
    correct = sum(record["correct"] for record in scored)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records.values():
        by_category[str(record["category"])].append(record)

    categories = {}
    for category, values in sorted(by_category.items()):
        category_scored = [
            value for value in values if isinstance(value.get("correct"), bool)
        ]
        category_correct = sum(value["correct"] for value in category_scored)
        categories[category] = {
            "samples": len(values),
            "parsed_predictions": sum(
                value.get("prediction") is not None for value in values
            ),
            "correct": category_correct,
            "accuracy": category_correct / len(values),
            "parsed_accuracy": (
                category_correct / len(category_scored) if category_scored else None
            ),
        }

    metrics = {
        "sources": [str(args.first.resolve()), str(args.remaining.resolve())],
        "samples": len(records),
        "phase_samples": {"first_650": len(first), "remaining": len(remaining)},
        "statuses": {"ok": len(records)},
        "parsed_predictions": len(parsed),
        "unparsed_predictions": len(records) - len(parsed),
        "unparsed_positions": sorted(
            position
            for position, record in records.items()
            if record.get("prediction") is None
        ),
        "correct": correct,
        "accuracy_denominator": EXPECTED_ROWS,
        "accuracy": correct / EXPECTED_ROWS,
        "parsed_accuracy": correct / len(scored),
        "elapsed_seconds_sum": sum(
            float(record.get("elapsed_seconds", 0)) for record in records.values()
        ),
        "coverage": {
            "overlap_count": 0,
            "missing_count": 0,
            "unexpected_count": 0,
            "positions": "0..3079",
        },
        "configuration": {
            "context_length": EXPECTED_CONTEXT_LENGTH,
            "image_size": EXPECTED_IMAGE_SIZE,
            "all_record_metadata_verified": True,
        },
        "categories": categories,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
