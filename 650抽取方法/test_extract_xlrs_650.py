#!/usr/bin/env python3

from __future__ import annotations

import unittest

from extract_xlrs_650 import (
    EXPECTED_CATEGORY_COUNTS,
    EXPECTED_SUBSET_SIZE,
    SAMPLES_PER_CATEGORY,
    TASK_PAIRS,
    evenly_spaced_offsets,
    select_category_positions,
)


class ColumnDataset:
    def __init__(self, categories: list[str], indices: list[int]):
        self.columns = {"category": categories, "index": indices}

    def __getitem__(self, key: str):
        return self.columns[key]

    def __len__(self) -> int:
        return len(self.columns["category"])


class SelectionTests(unittest.TestCase):
    def test_x05_rounding_rule(self):
        self.assertEqual(evenly_spaced_offsets(10, 3), [0, 4, 8])
        self.assertEqual(evenly_spaced_offsets(10, 2), [0, 9])
        self.assertEqual(evenly_spaced_offsets(3, 3), [0, 1, 2])

    def test_full_xlrs_shape_produces_13_by_50(self):
        categories = []
        indices = []
        for category in reversed(TASK_PAIRS):
            count = EXPECTED_CATEGORY_COUNTS[category]
            categories.extend([category] * count)
            indices.extend(range(count))
        dataset = ColumnDataset(categories, indices)

        positions, manifest = select_category_positions(dataset)

        self.assertEqual(len(positions), EXPECTED_SUBSET_SIZE)
        self.assertEqual(positions, sorted(positions))
        self.assertFalse(manifest["random_sampling"])
        for category in TASK_PAIRS:
            detail = manifest["categories"][category]
            expected_indices = evenly_spaced_offsets(
                EXPECTED_CATEGORY_COUNTS[category], SAMPLES_PER_CATEGORY
            )
            self.assertEqual(detail["indices"], expected_indices)


if __name__ == "__main__":
    unittest.main()
