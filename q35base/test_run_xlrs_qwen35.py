import unittest
from pathlib import Path

from datasets import Dataset, load_from_disk

from run_xlrs_qwen35 import (
    CONTEXT_LENGTH,
    CATEGORY_COUNTS,
    TARGET_IMAGE_SIZE,
    balanced_positions,
    extract_images,
    format_question,
    parse_answer,
    resolve_selection,
)


class PipelineUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_from_disk(
            str(Path(__file__).resolve().parents[1] / "data" / "XLRS-Bench-lite-760")
        )["train"]

    def test_local_760_reconstructs_exactly_650_rows(self):
        positions, manifest = balanced_positions(self.dataset)
        self.assertEqual(len(positions), 650)
        self.assertEqual(len(set(positions)), 650)
        self.assertEqual(manifest["mode"], "local-760-with-650-targets")

    def test_local_remaining_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full local 3,080-row"):
            resolve_selection(self.dataset, "remaining")

    def test_full_selection_and_remaining_partition_3080(self):
        categories = []
        indices = []
        for category, count in CATEGORY_COUNTS.items():
            categories.extend([category] * count)
            indices.extend(range(count))
        synthetic = Dataset.from_dict({"category": categories, "index": indices})
        selected, _ = resolve_selection(synthetic, "650")
        remaining, manifest = resolve_selection(synthetic, "remaining")
        self.assertEqual(len(selected), 650)
        self.assertEqual(len(remaining), 2430)
        self.assertTrue(set(selected).isdisjoint(remaining))
        self.assertEqual(set(selected) | set(remaining), set(range(3080)))
        self.assertEqual(manifest["samples"], 2430)

    def test_question_and_answer_protocol(self):
        row = self.dataset[0]
        prompt = format_question(row)
        self.assertIn(row["question"], prompt)
        self.assertIn("letter or letters in alphabetical order", prompt)
        self.assertEqual(parse_answer("<answer> C </answer>"), "C")
        self.assertEqual(parse_answer("B"), "B")
        self.assertEqual(parse_answer("<answer>A, C, D</answer>"), "ACD")
        self.assertEqual(parse_answer("Final answer: BCD"), "BCD")
        self.assertIsNone(parse_answer("I cannot decide"))

    def test_image_is_exactly_1024_square(self):
        images = extract_images(self.dataset[0], TARGET_IMAGE_SIZE)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].size, (TARGET_IMAGE_SIZE, TARGET_IMAGE_SIZE))
        self.assertEqual(CONTEXT_LENGTH, 16_384)

    def test_two_image_sample_preserves_and_resizes_both_images(self):
        images = extract_images(self.dataset[460], TARGET_IMAGE_SIZE)
        self.assertEqual(len(images), 2)
        self.assertEqual(
            [image.size for image in images],
            [(TARGET_IMAGE_SIZE, TARGET_IMAGE_SIZE)] * 2,
        )


if __name__ == "__main__":
    unittest.main()
