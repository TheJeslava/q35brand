#!/usr/bin/env python3
"""Run the independent GeoBrain Qwen3.5-9B + SAM3 XLRS pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
import torch

from pipeline_core import (
    BALANCED_650_SAMPLES_PER_CATEGORY,
    CONTEXT_LENGTH,
    DEFAULT_DATA_PATH,
    DEFAULT_FINAL_SPEC,
    DEFAULT_MODEL_PATH,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_STAGE0_PREFIX,
    EVIDENCE_MAX_SIDE,
    EXPAND_FRACTION,
    FULL_DATASET_SIZE,
    GLOBAL_MAX_SIDE,
    Qwen35Runner,
    Sam3TextLocalizer,
    append_jsonl,
    balanced_positions,
    build_final_content_manifest,
    build_stage0_prompt,
    execute_evidence,
    load_latest_jsonl,
    materialize_content,
    normalize_options,
    parse_answer,
    parse_stage0_output,
    sha256_file,
    summarize_final_records,
    build_stage0_retry_prompt,
    validate_stage0_against_question,
)


HERE = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = HERE / "runs" / "geobrain-xlrs-65"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("all", "stage0", "evidence", "final", "score"),
        default="all",
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--sam-checkpoint", type=Path, default=DEFAULT_SAM_CHECKPOINT)
    parser.add_argument(
        "--prefix",
        "--st0up",
        dest="prefix",
        type=Path,
        default=DEFAULT_STAGE0_PREFIX,
        help="Stage 0 text-only planning prefix (default: GeoBrain/prefix1.txt)",
    )
    parser.add_argument("--final-spec", type=Path, default=DEFAULT_FINAL_SPEC)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--selection",
        choices=("balanced", "650", "remaining", "all"),
        default="balanced",
        help=(
            "sample selection: configurable per-category balance, the canonical "
            "XLRS-650, its 2430-row complement, or all rows"
        ),
    )
    parser.add_argument("--samples-per-category", type=int, default=5)
    parser.add_argument(
        "--positions",
        help="comma-separated dataset positions; overrides balanced sampling",
    )
    parser.add_argument(
        "--redo-stage0-positions",
        help=(
            "comma-separated selected positions to recompute during the Stage 0 "
            "phase even when their latest record is already ok"
        ),
    )
    parser.add_argument(
        "--redo-evidence-positions",
        help=(
            "comma-separated selected positions to recompute during the evidence "
            "phase even when their latest record is already ok"
        ),
    )
    parser.add_argument(
        "--redo-final-positions",
        help=(
            "comma-separated selected positions to recompute during the final "
            "phase even when their latest record is already ok"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--stage0-max-new-tokens", type=int, default=1024)
    parser.add_argument("--stage0-max-attempts", type=int, default=3)
    parser.add_argument("--final-max-new-tokens", type=int, default=128)
    parser.add_argument("--global-max-side", type=int, default=GLOBAL_MAX_SIDE)
    parser.add_argument("--evidence-max-side", type=int, default=EVIDENCE_MAX_SIDE)
    parser.add_argument("--expand-fraction", type=float, default=EXPAND_FRACTION)
    parser.add_argument("--sam-confidence-threshold", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def load_dataset(path: Path, split: str) -> Dataset:
    loaded = load_from_disk(str(path))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise KeyError(f"dataset has splits {list(loaded)}, no {split!r}")
        return loaded[split]
    if not isinstance(loaded, Dataset):
        raise TypeError(f"expected Dataset or DatasetDict, got {type(loaded).__name__}")
    return loaded


def metadata_view(dataset: Dataset) -> Dataset:
    return dataset.remove_columns("image") if "image" in dataset.column_names else dataset


def parse_positions(value: str, dataset_length: int) -> list[int]:
    positions = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not positions:
        raise ValueError("--positions is empty")
    if len(set(positions)) != len(positions):
        raise ValueError("--positions contains duplicates")
    invalid = [position for position in positions if not 0 <= position < dataset_length]
    if invalid:
        raise ValueError(f"dataset positions are out of range: {invalid}")
    return positions


def resolve_selection(
    dataset: Dataset, args: argparse.Namespace
) -> tuple[list[int], dict[str, Any]]:
    if args.positions:
        positions = parse_positions(args.positions, len(dataset))
        categories = Counter(str(dataset[position]["category"]) for position in positions)
        return positions, {
            "selection": "explicit dataset positions",
            "samples": len(positions),
            "dataset_positions": positions,
            "category_counts": dict(sorted(categories.items())),
        }
    if args.selection == "all":
        positions = list(range(len(dataset)))
        return positions, {
            "selection": "all dataset rows",
            "samples": len(positions),
            "dataset_positions": positions,
        }
    if args.selection == "balanced":
        if args.samples_per_category <= 0:
            raise ValueError("--samples-per-category must be positive")
        return balanced_positions(
            list(dataset["category"]),
            list(dataset["index"]),
            args.samples_per_category,
        )

    if len(dataset) != FULL_DATASET_SIZE:
        raise ValueError(
            f"selection={args.selection} requires the full {FULL_DATASET_SIZE}-row "
            f"dataset, got {len(dataset)}"
        )
    selected_650, manifest_650 = balanced_positions(
        list(dataset["category"]),
        list(dataset["index"]),
        BALANCED_650_SAMPLES_PER_CATEGORY,
    )
    if args.selection == "650":
        manifest_650.update(
            {
                "selection": "canonical XLRS-650: index-sorted evenly spaced 50 per category",
                "random_sampling": False,
            }
        )
        return selected_650, manifest_650

    selected_set = set(selected_650)
    remaining = [position for position in range(len(dataset)) if position not in selected_set]
    if len(remaining) != FULL_DATASET_SIZE - len(selected_650):
        raise RuntimeError("remaining selection has an unexpected size")
    return remaining, {
        "selection": "complement of canonical XLRS-650",
        "random_sampling": False,
        "samples": len(remaining),
        "excluded_samples": len(selected_650),
        "excluded_dataset_positions": selected_650,
        "dataset_positions": remaining,
    }


def file_signature(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_manifest(
    args: argparse.Namespace,
    dataset: Dataset,
    positions: list[int],
    selection: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pipeline": "GeoBrain independent Stage0 -> evidence -> final-answer pipeline",
        "data_path": str(args.data_path.resolve()),
        "split": args.split,
        "source_rows": len(dataset),
        "selection": selection,
        "dataset_positions": positions,
        "model_path": str(args.model_path.resolve()),
        "sam_checkpoint": file_signature(args.sam_checkpoint),
        "stage0_prefix": file_signature(args.prefix),
        "final_prompt_spec": file_signature(args.final_spec),
        "configuration": {
            "context_length": args.context_length,
            "stage0_max_new_tokens": args.stage0_max_new_tokens,
            "stage0_max_attempts": args.stage0_max_attempts,
            "final_max_new_tokens": args.final_max_new_tokens,
            "global_max_side": args.global_max_side,
            "evidence_max_side": args.evidence_max_side,
            "expand_fraction_per_side": args.expand_fraction,
            "sam_confidence_threshold": args.sam_confidence_threshold,
            "seed": args.seed,
            "thinking_enabled": False,
            "decoding": "greedy",
            "stage0_images_supplied": 0,
        },
    }


def ensure_manifest(
    args: argparse.Namespace,
    dataset: Dataset,
    positions: list[int],
    selection: dict[str, Any],
) -> dict[str, Any]:
    path = args.run_dir / "manifest.json"
    proposed = build_manifest(args, dataset, positions, selection)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != proposed:
            raise RuntimeError(
                f"run manifest differs from requested configuration: {path}"
            )
        return existing
    args.run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(proposed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return proposed


def stage_path(run_dir: Path, stage: str) -> Path:
    return run_dir / f"{stage}.jsonl"


def completed_positions(path: Path) -> set[int]:
    records, _, _ = load_latest_jsonl(path)
    return {
        position for position, record in records.items() if record.get("status") == "ok"
    }


def require_writable_stage(path: Path, resume: bool) -> None:
    if path.exists() and not resume:
        raise FileExistsError(f"stage output exists; pass --resume: {path}")


def run_stage0(
    args: argparse.Namespace, dataset: Dataset, positions: list[int]
) -> None:
    output = stage_path(args.run_dir, "stage0")
    require_writable_stage(output, args.resume)
    completed = completed_positions(output) if args.resume else set()
    if args.redo_stage0_positions:
        if not args.resume:
            raise ValueError("--redo-stage0-positions requires --resume")
        redo = set(parse_positions(args.redo_stage0_positions, len(dataset)))
        outside_selection = sorted(redo - set(positions))
        if outside_selection:
            raise ValueError(
                "redo Stage 0 positions are outside the selected experiment: "
                f"{outside_selection}"
            )
        completed -= redo
    todo = [position for position in positions if position not in completed]
    print(
        json.dumps(
            {"phase": "stage0", "selected": len(positions), "todo": len(todo)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not todo:
        return
    prefix = args.prefix.read_text(encoding="utf-8")
    runner = Qwen35Runner(args.model_path, args.context_length)
    try:
        for ordinal, position in enumerate(todo, start=1):
            row = dataset[position]
            started = time.perf_counter()
            base = {
                "dataset_position": position,
                "index": int(row.get("index", -1)),
                "path": row.get("path"),
                "category": row.get("category"),
                "l2_category": row.get("l2-category"),
                "question": row.get("question"),
                "options": normalize_options(row.get("multi-choice options")),
                "reference_answer_not_supplied_to_stage0": row.get("answer"),
                "stage0_images_supplied": 0,
                "prefix_path": str(args.prefix.resolve()),
                "prefix_sha256": sha256_file(args.prefix),
            }
            try:
                user_prompt = build_stage0_prompt(
                    prefix, base["question"], base["options"]
                )
                attempt_prompt = user_prompt
                attempts: list[dict[str, Any]] = []
                for attempt_number in range(1, args.stage0_max_attempts + 1):
                    generated = runner.generate(
                        [{"type": "text", "text": attempt_prompt}],
                        max_new_tokens=args.stage0_max_new_tokens,
                        add_vision_id=False,
                    )
                    forbidden_markers = [
                        marker
                        for marker in (
                            "<|image_pad|>",
                            "<|vision_start|>",
                            "<|vision_end|>",
                        )
                        if marker in generated["rendered_prompt"]
                    ]
                    parsed, json_error, schema_errors = parse_stage0_output(
                        generated["raw_output"]
                    )
                    if json_error is None:
                        schema_errors.extend(
                            validate_stage0_against_question(parsed, base["question"])
                        )
                    attempt_ok = (
                        json_error is None
                        and not schema_errors
                        and not forbidden_markers
                    )
                    attempts.append(
                        {
                            "attempt": attempt_number,
                            "user_prompt": attempt_prompt,
                            **generated,
                            "vision_markers_present": forbidden_markers,
                            "parsed_output": parsed,
                            "valid_json": json_error is None,
                            "json_error": json_error,
                            "schema_valid": json_error is None and not schema_errors,
                            "schema_errors": schema_errors,
                            "status": "ok" if attempt_ok else "error",
                        }
                    )
                    if attempt_ok or attempt_number == args.stage0_max_attempts:
                        break
                    retry_errors = (
                        [json_error]
                        if json_error is not None
                        else schema_errors
                        or [f"unexpected vision markers: {forbidden_markers}"]
                    )
                    attempt_prompt = build_stage0_retry_prompt(
                        user_prompt, retry_errors
                    )
                final_attempt = attempts[-1]
                record = {
                    **base,
                    "user_prompt": user_prompt,
                    "final_user_prompt": final_attempt["user_prompt"],
                    "attempt_count": len(attempts),
                    "attempts": attempts,
                    **{
                        key: value
                        for key, value in final_attempt.items()
                        if key not in {"attempt", "user_prompt"}
                    },
                    "elapsed_seconds": time.perf_counter() - started,
                }
                if record["status"] != "ok":
                    record["error"] = (
                        record["json_error"]
                        or "; ".join(record["schema_errors"])
                        or "unexpected vision markers: "
                        f"{record['vision_markers_present']}"
                    )
            except Exception as exc:
                record = {
                    **base,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": time.perf_counter() - started,
                }
            append_jsonl(output, record)
            print(
                f"stage0 {ordinal}/{len(todo)} position={position} "
                f"status={record['status']} schema_valid={record.get('schema_valid')}",
                flush=True,
            )
    finally:
        runner.close()


def run_evidence(
    args: argparse.Namespace, dataset: Dataset, positions: list[int]
) -> None:
    stage0_records, _, _ = load_latest_jsonl(stage_path(args.run_dir, "stage0"))
    missing = [position for position in positions if position not in stage0_records]
    if missing:
        raise RuntimeError(f"stage0 records are missing positions: {missing[:20]}")
    output = stage_path(args.run_dir, "evidence")
    require_writable_stage(output, args.resume)
    completed = completed_positions(output) if args.resume else set()
    if args.redo_evidence_positions:
        if not args.resume:
            raise ValueError("--redo-evidence-positions requires --resume")
        redo = set(parse_positions(args.redo_evidence_positions, len(dataset)))
        outside_selection = sorted(redo - set(positions))
        if outside_selection:
            raise ValueError(
                "redo evidence positions are outside the selected experiment: "
                f"{outside_selection}"
            )
        completed -= redo
    todo = [position for position in positions if position not in completed]
    print(
        json.dumps(
            {"phase": "evidence", "selected": len(positions), "todo": len(todo)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not todo:
        return
    localizer = Sam3TextLocalizer(
        args.sam_checkpoint,
        confidence_threshold=args.sam_confidence_threshold,
        device="cuda",
    )
    try:
        for ordinal, position in enumerate(todo, start=1):
            stage0_record = stage0_records[position]
            if stage0_record.get("status") != "ok":
                record = {
                    "dataset_position": position,
                    "index": stage0_record.get("index"),
                    "category": stage0_record.get("category"),
                    "question": stage0_record.get("question"),
                    "status": "error",
                    "error": "stage0 record is not ok",
                }
            else:
                try:
                    row = dataset[position]
                    record = execute_evidence(
                        row=row,
                        dataset_position=position,
                        stage0_payload=stage0_record["parsed_output"],
                        localizer=localizer,
                        run_dir=args.run_dir,
                        global_max_side=args.global_max_side,
                        evidence_max_side=args.evidence_max_side,
                        expand_fraction=args.expand_fraction,
                    )
                except Exception as exc:
                    record = {
                        "dataset_position": position,
                        "index": stage0_record.get("index"),
                        "category": stage0_record.get("category"),
                        "question": stage0_record.get("question"),
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            append_jsonl(output, record)
            print(
                f"evidence {ordinal}/{len(todo)} position={position} "
                f"status={record['status']} failed_ops={record.get('failed_operation_count')}",
                flush=True,
            )
            gc.collect()
    finally:
        localizer.close()


def run_final(
    args: argparse.Namespace, dataset: Dataset, positions: list[int]
) -> None:
    evidence_records, _, _ = load_latest_jsonl(stage_path(args.run_dir, "evidence"))
    missing = [position for position in positions if position not in evidence_records]
    if missing:
        raise RuntimeError(f"evidence records are missing positions: {missing[:20]}")
    output = stage_path(args.run_dir, "final")
    require_writable_stage(output, args.resume)
    completed = completed_positions(output) if args.resume else set()
    if args.redo_final_positions:
        if not args.resume:
            raise ValueError("--redo-final-positions requires --resume")
        redo = set(parse_positions(args.redo_final_positions, len(dataset)))
        outside_selection = sorted(redo - set(positions))
        if outside_selection:
            raise ValueError(
                "redo final positions are outside the selected experiment: "
                f"{outside_selection}"
            )
        completed -= redo
    todo = [position for position in positions if position not in completed]
    print(
        json.dumps(
            {"phase": "final", "selected": len(positions), "todo": len(todo)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not todo:
        return
    runner = Qwen35Runner(args.model_path, args.context_length)
    try:
        for ordinal, position in enumerate(todo, start=1):
            row = dataset[position]
            evidence = evidence_records[position]
            started = time.perf_counter()
            base = {
                "dataset_position": position,
                "index": int(row.get("index", -1)),
                "path": row.get("path"),
                "category": row.get("category"),
                "question": row.get("question"),
                "options": normalize_options(row.get("multi-choice options")),
                "answer": str(row.get("answer", "")).strip().upper() or None,
                "final_prompt_spec_path": str(args.final_spec.resolve()),
                "final_prompt_spec_sha256": sha256_file(args.final_spec),
            }
            if evidence.get("status") != "ok":
                record = {
                    **base,
                    "status": "error",
                    "error": "evidence record is not ok",
                    "elapsed_seconds": time.perf_counter() - started,
                }
            else:
                images: list[Image.Image] = []
                try:
                    content_manifest = build_final_content_manifest(row, evidence)
                    content, images = materialize_content(
                        content_manifest, args.run_dir
                    )
                    generated = runner.generate(
                        content,
                        max_new_tokens=args.final_max_new_tokens,
                        add_vision_id=True,
                    )
                    prediction = parse_answer(generated["raw_output"])
                    record = {
                        **base,
                        "content_manifest": content_manifest,
                        **generated,
                        "prediction": prediction,
                        "correct": (
                            prediction == base["answer"]
                            if prediction is not None and base["answer"] is not None
                            else None
                        ),
                        "status": "ok",
                    }
                except Exception as exc:
                    record = {
                        **base,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                finally:
                    for image in images:
                        image.close()
            append_jsonl(output, record)
            print(
                f"final {ordinal}/{len(todo)} position={position} "
                f"status={record['status']} prediction={record.get('prediction')}",
                flush=True,
            )
    finally:
        runner.close()


def write_score(run_dir: Path, positions: list[int]) -> dict[str, Any]:
    final_path = stage_path(run_dir, "final")
    records, valid_lines, invalid_lines = load_latest_jsonl(final_path)
    metrics = summarize_final_records(records, positions)
    metrics.update(
        {
            "input": str(final_path.resolve()),
            "jsonl_valid_lines": valid_lines,
            "jsonl_invalid_lines": invalid_lines,
            "duplicate_lines": valid_lines - len(records),
        }
    )
    output = run_dir / "metrics.json"
    output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


def validate_args(args: argparse.Namespace) -> None:
    for path, label in (
        (args.data_path, "data path"),
        (args.model_path, "model path"),
        (args.sam_checkpoint, "SAM checkpoint"),
        (args.prefix, "Stage 0 prefix"),
        (args.final_spec, "final prompt spec"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if args.context_length != CONTEXT_LENGTH:
        raise ValueError(f"this pipeline requires context_length={CONTEXT_LENGTH}")
    if args.stage0_max_new_tokens <= 0 or args.final_max_new_tokens <= 0:
        raise ValueError("generation limits must be positive")
    if args.stage0_max_attempts <= 0:
        raise ValueError("stage0-max-attempts must be positive")
    if args.global_max_side <= 0 or args.evidence_max_side <= 0:
        raise ValueError("image size limits must be positive")
    if args.expand_fraction < 0:
        raise ValueError("expand fraction must be non-negative")
    if not 0 <= args.sam_confidence_threshold < 1:
        raise ValueError("SAM confidence threshold must be in [0, 1)")


def main() -> int:
    args = parse_args()
    validate_args(args)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    full_dataset = load_dataset(args.data_path, args.split)
    meta_dataset = metadata_view(full_dataset)
    positions, selection = resolve_selection(meta_dataset, args)
    ensure_manifest(args, meta_dataset, positions, selection)

    if args.phase in {"all", "stage0"}:
        run_stage0(args, meta_dataset, positions)
        gc.collect()
        torch.cuda.empty_cache()
    if args.phase in {"all", "evidence"}:
        run_evidence(args, full_dataset, positions)
        gc.collect()
        torch.cuda.empty_cache()
    if args.phase in {"all", "final"}:
        run_final(args, meta_dataset, positions)
        gc.collect()
        torch.cuda.empty_cache()
    if args.phase in {"all", "score"}:
        write_score(args.run_dir, positions)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted; rerun with --resume", file=sys.stderr, flush=True)
        raise SystemExit(130)
