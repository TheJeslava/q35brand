#!/usr/bin/env python3
"""Reproduce the exact balanced XLRS-650 selection rule used by x05."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from datasets import DatasetDict, load_from_disk


DATASET_ID = "initiacms/XLRS-Bench-lite"
DATASET_REVISION = "e540ee2aa745ce9a83784ae76541ddb7f79f03ac"
SAMPLES_PER_CATEGORY = 50
TASK_PAIRS = (
    "Complex reasoning/Anomaly Detection and Interpretation",
    "Complex reasoning/Environmental condition reasoning",
    "Complex reasoning/Route planning",
    "Counting/Counting with changing detection",
    "Counting/Counting with complex reasoning",
    "Counting/Overall counting",
    "Counting/Regional counting",
    "Land use classification/Overall Land use classification",
    "Land use classification/Regional Land use classification",
    "Object properties/Object classification",
    "Object properties/Object color",
    "Object properties/Object motion state",
    "Object spatial relationship/Object spatial relationship",
)
EXPECTED_CATEGORY_COUNTS = {
    "Complex reasoning/Anomaly Detection and Interpretation": 100,
    "Complex reasoning/Environmental condition reasoning": 100,
    "Complex reasoning/Route planning": 100,
    "Counting/Counting with changing detection": 60,
    "Counting/Counting with complex reasoning": 100,
    "Counting/Overall counting": 60,
    "Counting/Regional counting": 100,
    "Land use classification/Overall Land use classification": 100,
    "Land use classification/Regional Land use classification": 200,
    "Object properties/Object classification": 800,
    "Object properties/Object color": 800,
    "Object properties/Object motion state": 60,
    "Object spatial relationship/Object spatial relationship": 500,
}
EXPECTED_FULL_SIZE = sum(EXPECTED_CATEGORY_COUNTS.values())
EXPECTED_SUBSET_SIZE = len(TASK_PAIRS) * SAMPLES_PER_CATEGORY


def evenly_spaced_offsets(total: int, count: int) -> list[int]:
    """Return the deterministic offsets used verbatim by x05."""
    if total <= 0:
        raise ValueError("total must be positive")
    if count <= 0 or count > total:
        raise ValueError(f"count must be in [1, {total}], got {count}")
    if count == total:
        return list(range(total))
    if count == 1:
        return [0]
    if count == 2:
        return [0, total - 1]

    upper = total - 2
    denominator = count - 1
    offsets = [
        (2 * position * upper + denominator) // (2 * denominator)
        for position in range(count)
    ]
    if len(set(offsets)) != count:
        raise RuntimeError(f"failed to select {count} unique offsets from {total}")
    return offsets


def select_category_positions(dataset) -> tuple[list[int], dict]:
    """Select 50 index-sorted, evenly spaced rows from every XLRS category."""
    observed_counts = Counter(str(value) for value in dataset["category"])
    expected_counts = Counter(EXPECTED_CATEGORY_COUNTS)
    if observed_counts != expected_counts:
        raise ValueError(
            "XLRS category counts do not match the x05 full split: "
            f"expected={dict(expected_counts)}, observed={dict(observed_counts)}"
        )
    if len(dataset) != EXPECTED_FULL_SIZE:
        raise ValueError(
            f"expected {EXPECTED_FULL_SIZE} full-split rows, got {len(dataset)}"
        )

    sample_indices = dataset["index"]
    rows_by_category: dict[str, list[tuple[int, int]]] = {
        category: [] for category in TASK_PAIRS
    }
    for dataset_position, (category, sample_index) in enumerate(
        zip(dataset["category"], sample_indices)
    ):
        rows_by_category[str(category)].append(
            (int(sample_index), dataset_position)
        )

    selected_by_category: dict[str, list[int]] = {}
    for category in TASK_PAIRS:
        rows = sorted(rows_by_category[category])
        offsets = evenly_spaced_offsets(len(rows), SAMPLES_PER_CATEGORY)
        selected_by_category[category] = [rows[offset][1] for offset in offsets]

    positions = sorted(
        dataset_position
        for category in TASK_PAIRS
        for dataset_position in selected_by_category[category]
    )
    if len(positions) != EXPECTED_SUBSET_SIZE or len(set(positions)) != len(positions):
        raise RuntimeError("selection is not 650 unique dataset rows")

    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "selection_rule": "x05 index-sorted evenly-spaced 50 per category",
        "random_sampling": False,
        "samples": len(positions),
        "samples_per_category": SAMPLES_PER_CATEGORY,
        "categories": {
            category: {
                "available": len(rows_by_category[category]),
                "selected": len(selected_by_category[category]),
                "dataset_positions": selected_by_category[category],
                "indices": [
                    int(sample_indices[position])
                    for position in selected_by_category[category]
                ],
            }
            for category in TASK_PAIRS
        },
    }
    return positions, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the deterministic x05 balanced XLRS-650 subset."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="load_from_disk path for the full 3,080-row XLRS-Bench-lite dataset",
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=Path("xlrs650.selection.json"),
        help="output JSON manifest path",
    )
    parser.add_argument(
        "--subset-output",
        type=Path,
        help="optional save_to_disk path for the selected 650-row DatasetDict",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.selection_output.exists():
        raise FileExistsError(args.selection_output)
    if args.subset_output is not None and args.subset_output.exists():
        raise FileExistsError(args.subset_output)

    loaded = load_from_disk(str(args.data_path))
    if isinstance(loaded, DatasetDict):
        if "train" not in loaded:
            raise KeyError("the loaded DatasetDict has no train split")
        dataset = loaded["train"]
    else:
        dataset = loaded

    positions, manifest = select_category_positions(dataset)
    if args.subset_output is not None:
        subset = DatasetDict({"train": dataset.select(positions)})
        subset.save_to_disk(str(args.subset_output))

    args.selection_output.parent.mkdir(parents=True, exist_ok=True)
    args.selection_output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"selected {len(positions)} rows (13 categories x 50); "
        f"manifest={args.selection_output}"
    )
    if args.subset_output is not None:
        print(f"subset={args.subset_output}")


if __name__ == "__main__":
    main()
