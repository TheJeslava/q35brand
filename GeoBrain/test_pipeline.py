#!/usr/bin/env python3
"""Unit and offline integration tests for the GeoBrain XLRS pipeline."""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from pipeline_core import (
    CATEGORY_COUNTS,
    BALANCED_650_SAMPLES_PER_CATEGORY,
    DEFAULT_STAGE0_PREFIX,
    GLOBAL_THUMBNAIL_PROMPT,
    MULTIPLE_ANSWER_PROMPT,
    OLUC_CATEGORY,
    SINGLE_ANSWER_PROMPT,
    balanced_positions,
    build_final_content_manifest,
    build_global_thumbnail,
    build_stage0_prompt,
    build_stage0_retry_prompt,
    execute_evidence,
    expand_box,
    is_degenerate_box,
    map_thumbnail_box_to_source,
    parse_answer,
    parse_stage0_output,
    resize_longest,
    select_region_candidate_for_layout,
    validate_stage0_against_question,
)


class FakeLocalizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def locate(self, image: Image.Image, prompt: str) -> dict[str, object]:
        call = {
            "prompt": prompt,
            "image_size_wh": list(image.size),
            "confidence_threshold": 0.0,
            "candidate_count": 1,
            "selected": {"box_xyxy": [10.0, 10.0, 40.0, 30.0], "score": 0.9},
            "top_candidates": [
                {"box_xyxy": [10.0, 10.0, 40.0, 30.0], "score": 0.9}
            ],
            "elapsed_seconds": 0.0,
        }
        self.calls.append(call)
        return call


def sample_payload() -> dict[str, object]:
    return {
        "operations": [
            {
                "code": "BX",
                "description": "Inspect the supplied box.",
                "target": {"bounding_box": [20, 10, 180, 90]},
            },
            {
                "code": "YP",
                "description": "Inspect the requested area.",
                "target": {"region": "the upper-left area"},
            },
            {
                "code": "WR",
                "description": "Inspect the whole image.",
                "target": {"scope": "entire image"},
            },
            {
                "code": "TH",
                "description": "Locate both requested objects.",
                "target": {
                    "region": "the central area",
                    "objects": ["blue car", "yellow bear"],
                },
            },
        ],
        "conclusion": {
            "code": "CO",
            "description": "Combine the visual evidence to select the answer.",
        },
    }


def sample_row(category: str = "Object properties/Object color") -> dict[str, object]:
    return {
        "path": "synthetic.png",
        "index": 7,
        "question": "Which option is correct?",
        "multi-choice options": ["(A) One", "(B) Two", "(C) Three", "(D) Four"],
        "answer": "B",
        "category": category,
        "l2-category": "default",
        "image": [Image.new("RGB", (200, 100), (80, 90, 100))],
    }


class GeoBrainTests(unittest.TestCase):
    def test_stage0_prompt_uses_prefix_question_options_and_no_image(self) -> None:
        self.assertEqual(DEFAULT_STAGE0_PREFIX.name, "prefix1.txt")
        prefix = DEFAULT_STAGE0_PREFIX.read_text(encoding="utf-8")
        prompt = build_stage0_prompt(prefix, "Where is it?", ["(A) L", "(B) R"])
        self.assertTrue(prompt.startswith(prefix.rstrip()))
        self.assertIn("Where is it?", prompt)
        self.assertIn("Options:\n(A) L\n(B) R", prompt)
        self.assertNotIn("<|image_pad|>", prompt)

    def test_stage0_schema_parser(self) -> None:
        parsed, json_error, schema_errors = parse_stage0_output(
            json.dumps(sample_payload())
        )
        self.assertEqual(parsed, sample_payload())
        self.assertIsNone(json_error)
        self.assertEqual(schema_errors, [])

    def test_bx_must_be_usable_and_explicitly_supplied(self) -> None:
        payload = sample_payload()
        parsed, json_error, schema_errors = parse_stage0_output(json.dumps(payload))
        self.assertIsNone(json_error)
        self.assertEqual(schema_errors, [])
        self.assertTrue(
            validate_stage0_against_question(parsed, "How many cars are in the circle?")
        )
        explicit_question = "Inspect it. Bounding box: [20, 10, 180, 90]."
        self.assertEqual(validate_stage0_against_question(parsed, explicit_question), [])

        payload["operations"][0]["target"]["bounding_box"] = [0, 0, 0, 0]
        parsed, _, schema_errors = parse_stage0_output(json.dumps(payload))
        self.assertEqual(schema_errors, [])
        self.assertTrue(is_degenerate_box([0, 0, 0, 0]))
        self.assertEqual(
            validate_stage0_against_question(parsed, "How many cars are in the circle?"),
            [],
        )

    def test_stage0_retry_prompt_preserves_original_and_explains_bx_rule(self) -> None:
        original = "PREFIX\nQUESTION\nOptions:\n(A) one"
        retried = build_stage0_retry_prompt(original, ["invalid BX"])
        self.assertTrue(retried.startswith(original))
        self.assertIn("invalid BX", retried)
        self.assertIn("never invent placeholder coordinates", retried)
        self.assertIn("replace the empty TH operation with YP", retried)
        self.assertIn("split it into one TH operation per image", retried)

    def test_stage0_rejects_one_th_operation_spanning_two_images(self) -> None:
        payload = sample_payload()
        payload["operations"] = [
            {
                "code": "TH",
                "description": "Compare the marked buildings.",
                "target": {
                    "region": "The two images provided",
                    "objects": [
                        "The building in the first image",
                        "The building in the second image",
                    ],
                },
            }
        ]
        errors = validate_stage0_against_question(payload, "Compare both images.")
        self.assertEqual(len(errors), 1)
        self.assertIn("one TH operation per image", errors[0])

    def test_resize_only_when_longest_side_exceeds_limit(self) -> None:
        unchanged, unchanged_meta = resize_longest(
            Image.new("RGB", (800, 400)), 1024
        )
        resized, resized_meta = resize_longest(Image.new("RGB", (2048, 1024)), 1024)
        self.assertEqual(unchanged.size, (800, 400))
        self.assertFalse(unchanged_meta["resized"])
        self.assertEqual(resized.size, (1024, 512))
        self.assertTrue(resized_meta["resized"])

    def test_expansion_adds_ten_percent_per_side_and_clamps(self) -> None:
        self.assertEqual(expand_box([20, 10, 120, 60], 200, 100, 0.10), [10, 5, 130, 65])
        self.assertEqual(expand_box([0, 0, 100, 50], 200, 100, 0.10), [0, 0, 110, 55])

    def test_multimage_thumbnail_maps_detection_back_to_source(self) -> None:
        thumbnail, layouts = build_global_thumbnail(
            [Image.new("RGB", (200, 100)), Image.new("RGB", (100, 200))],
            max_side=256,
        )
        second = layouts[1]["canvas_content_box_xyxy"]
        mapped = map_thumbnail_box_to_source(second, layouts)
        self.assertEqual(thumbnail.size, (256, 256))
        self.assertEqual(mapped["image_index"], 1)
        for actual, expected in zip(mapped["source_box_xyxy"], [0, 0, 100, 200]):
            self.assertAlmostEqual(actual, expected)

    def test_region_candidate_skips_label_band_and_honors_image_ordinal(self) -> None:
        _, layouts = build_global_thumbnail(
            [Image.new("RGB", (200, 100)), Image.new("RGB", (100, 200))],
            max_side=256,
        )
        first = layouts[0]["canvas_content_box_xyxy"]
        second = layouts[1]["canvas_content_box_xyxy"]
        label_candidate = {
            "box_xyxy": [second[0], 1, second[2], 5],
            "score": 0.9,
        }
        wrong_image_candidate = {"box_xyxy": second, "score": 0.8}
        first_image_candidate = {"box_xyxy": first, "score": 0.7}
        call = {
            "selected": label_candidate,
            "top_candidates": [
                label_candidate,
                wrong_image_candidate,
                first_image_candidate,
            ],
        }
        selected = select_region_candidate_for_layout(
            call, layouts, "the marked region in the first image"
        )
        self.assertEqual(selected["selected"], first_image_candidate)
        self.assertEqual(selected["selected_candidate_rank"], 3)
        self.assertEqual(selected["requested_image_index"], 0)
        self.assertEqual(selected["model_top_selected"], label_candidate)

    def test_evidence_execution_obeys_operation_specific_rules(self) -> None:
        row = sample_row()
        localizer = FakeLocalizer()
        with tempfile.TemporaryDirectory() as directory:
            record = execute_evidence(
                row=row,
                dataset_position=3,
                stage0_payload=sample_payload(),
                localizer=localizer,
                run_dir=Path(directory),
                global_max_side=100,
                evidence_max_side=64,
                expand_fraction=0.10,
            )
            self.assertEqual(record["status"], "ok")
            bx, yp, wr, th = record["operations"]
            self.assertEqual(bx["sam_calls"], [])
            self.assertLessEqual(max(bx["evidence_image"]["size_wh"]), 64)
            self.assertEqual(yp["expand_fraction_per_side"], 0.10)
            self.assertEqual(wr["status"], "skipped")
            self.assertEqual(th["object_count"], 2)
            self.assertEqual(th["object_sam_call_count"], 2)
            self.assertEqual(
                [call["object"] for call in th["object_localizations"]],
                ["blue car", "yellow bear"],
            )
            colors = [tuple(call["color_rgb"]) for call in th["object_localizations"]]
            self.assertEqual(len(set(colors)), 2)
            self.assertEqual(
                [call["prompt"] for call in localizer.calls],
                ["the upper-left area", "the central area", "blue car", "yellow bear"],
            )
            self.assertLessEqual(max(th["evidence_image"]["size_wh"]), 64)

    def test_final_content_has_one_global_image_ordered_evidence_and_no_wr(self) -> None:
        row = sample_row()
        with tempfile.TemporaryDirectory() as directory:
            record = execute_evidence(
                row=row,
                dataset_position=3,
                stage0_payload=sample_payload(),
                localizer=FakeLocalizer(),
                run_dir=Path(directory),
                global_max_side=100,
                evidence_max_side=64,
            )
            content = build_final_content_manifest(row, record)
        texts = [item["text"] for item in content if item["type"] == "text"]
        images = [item for item in content if item["type"] == "image"]
        joined = "\n".join(texts)
        self.assertEqual(texts.count(GLOBAL_THUMBNAIL_PROMPT), 1)
        self.assertEqual(len(images), 4)  # one global plus BX, YP, and TH
        self.assertIn("Evidence E01", joined)
        self.assertIn("Evidence E02", joined)
        self.assertIn("Evidence E03", joined)
        self.assertNotIn("Evidence E04", joined)
        self.assertNotIn("Operation:", joined)
        self.assertNotIn("Inspect the whole image", joined)
        self.assertNotIn("Image processing:", joined)
        self.assertNotIn("Localized broader-region box", joined)
        self.assertTrue(texts[-1].endswith(SINGLE_ANSWER_PROMPT))

    def test_degenerate_bx_is_absent_from_evidence_and_final_input(self) -> None:
        row = sample_row()
        payload = {
            "operations": [
                {
                    "code": "BX",
                    "description": "Inspect an unusable placeholder box.",
                    "target": {"bounding_box": [0, 0, 0, 0]},
                },
                {
                    "code": "WR",
                    "description": "Inspect the full image.",
                    "target": {"scope": "entire image"},
                },
            ],
            "conclusion": {
                "code": "CO",
                "description": "Use the available global evidence.",
            },
        }
        localizer = FakeLocalizer()
        with tempfile.TemporaryDirectory() as directory:
            record = execute_evidence(
                row=row,
                dataset_position=8,
                stage0_payload=payload,
                localizer=localizer,
                run_dir=Path(directory),
                global_max_side=100,
                evidence_max_side=64,
            )
            content = build_final_content_manifest(row, record)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["failed_operation_count"], 0)
        self.assertEqual(record["actionable_operation_count"], 0)
        self.assertEqual(record["operations"][0]["ignored_reason"], "degenerate_bx")
        self.assertEqual(localizer.calls, [])
        texts = [item["text"] for item in content if item["type"] == "text"]
        images = [item for item in content if item["type"] == "image"]
        joined = "\n".join(texts)
        self.assertEqual(len(images), 1)
        self.assertNotIn("Evidence E01", joined)
        self.assertNotIn("Inspect an unusable placeholder box", joined)
        self.assertNotIn("Source bounding box", joined)

    def test_oluc_uses_official_multiple_answer_prompt(self) -> None:
        row = sample_row(OLUC_CATEGORY)
        with tempfile.TemporaryDirectory() as directory:
            record = execute_evidence(
                row=row,
                dataset_position=3,
                stage0_payload=sample_payload(),
                localizer=FakeLocalizer(),
                run_dir=Path(directory),
                global_max_side=100,
                evidence_max_side=64,
            )
            content = build_final_content_manifest(row, record)
        self.assertTrue(content[-1]["text"].endswith(MULTIPLE_ANSWER_PROMPT))

    def test_q35base_answer_protocol(self) -> None:
        self.assertEqual(parse_answer("<answer> C </answer>"), "C")
        self.assertEqual(parse_answer("B"), "B")
        self.assertEqual(parse_answer("<answer>A, C, D</answer>"), "ACD")
        self.assertEqual(parse_answer("Final answer: BCD"), "BCD")
        self.assertIsNone(parse_answer("I cannot decide"))

    def test_balanced_default_selection_shape(self) -> None:
        categories: list[str] = []
        indices: list[int] = []
        for category, count in CATEGORY_COUNTS.items():
            categories.extend([category] * count)
            indices.extend(range(count))
        positions, manifest = balanced_positions(categories, indices, 5)
        self.assertEqual(len(positions), 65)
        self.assertEqual(len(set(positions)), 65)
        self.assertEqual(manifest["category_count"], 13)
        self.assertEqual(positions, sorted(positions))

    def test_canonical_650_matches_authoritative_extractor(self) -> None:
        categories: list[str] = []
        indices: list[int] = []
        for category, count in reversed(CATEGORY_COUNTS.items()):
            categories.extend([category] * count)
            indices.extend(range(count))
        ours, _ = balanced_positions(
            categories, indices, BALANCED_650_SAMPLES_PER_CATEGORY
        )

        extractor_path = (
            Path(__file__).resolve().parents[1]
            / "650抽取方法"
            / "extract_xlrs_650.py"
        )
        spec = importlib.util.spec_from_file_location("xlrs_650_extractor", extractor_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class ColumnDataset:
            def __init__(self) -> None:
                self.columns = {"category": categories, "index": indices}

            def __getitem__(self, key: str) -> list[object]:
                return self.columns[key]

            def __len__(self) -> int:
                return len(categories)

        authoritative, _ = module.select_category_positions(ColumnDataset())
        self.assertEqual(len(ours), 650)
        self.assertEqual(ours, authoritative)
        remaining = [position for position in range(3080) if position not in set(ours)]
        self.assertEqual(len(remaining), 2430)
        self.assertEqual(set(ours) | set(remaining), set(range(3080)))


if __name__ == "__main__":
    unittest.main()
