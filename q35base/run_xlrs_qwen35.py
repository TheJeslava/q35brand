#!/usr/bin/env python3
"""Run local Qwen3.5-9B on XLRS-Bench rows.

This is an independent XLRS adapter. It does not import or depend on any
other local experiment pipeline. The only dataset-specific selection logic is
the deterministic 50-per-category rule described in 650抽取方法.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "XLRS-Bench-lite-760"
DEFAULT_MODEL_PATH = ROOT / "checkpoints" / "Qwen3.5-9B"

DATASET_ID = "initiacms/XLRS-Bench-lite"
DATASET_REVISION = "e540ee2aa745ce9a83784ae76541ddb7f79f03ac"
FULL_DATASET_SIZE = 3080
N_CATEGORIES = 13
SAMPLES_PER_CATEGORY = 50
TARGET_IMAGE_SIZE = 1024
CONTEXT_LENGTH = 16_384

CATEGORY_COUNTS: dict[str, int] = {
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


def evenly_spaced_offsets(total: int, count: int) -> list[int]:
    """Return the exact integer offsets used for the 650-row selection."""
    if total <= 0 or count <= 0 or count > total:
        raise ValueError(f"invalid selection total={total}, count={count}")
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
        raise RuntimeError(f"selection offsets are not unique: total={total}, count={count}")
    return offsets


def _column_values(dataset: Dataset, name: str) -> list[Any]:
    try:
        return list(dataset[name])
    except KeyError as exc:
        raise KeyError(f"dataset is missing required column {name!r}") from exc


def balanced_positions(dataset: Dataset) -> tuple[list[int], dict[str, Any]]:
    """Select 50 rows per category from either the full set or local 760 set.

    For a full 3,080-row dataset, rows are sorted by their integer ``index``
    inside each category. For the local 760-row artifact, all 650 target rows
    are present and the same target index sets are matched against the rows;
    the 110 supplemental rows are consequently excluded.
    """
    categories = [str(value) for value in _column_values(dataset, "category")]
    indices = [int(value) for value in _column_values(dataset, "index")]
    observed = Counter(categories)
    target_categories = set(CATEGORY_COUNTS)
    if set(observed) != target_categories:
        raise ValueError(
            "unexpected XLRS categories: "
            f"expected={sorted(target_categories)}, observed={sorted(observed)}"
        )

    full_mode = len(dataset) == FULL_DATASET_SIZE and all(
        observed[name] == count for name, count in CATEGORY_COUNTS.items()
    )
    local_760_mode = len(dataset) == 760
    if not full_mode and not local_760_mode:
        raise ValueError(
            f"expected either the full {FULL_DATASET_SIZE}-row split or the local "
            f"760-row artifact, got {len(dataset)} rows"
        )

    selected: list[int] = []
    selected_by_category: dict[str, dict[str, Any]] = {}
    for category, available in CATEGORY_COUNTS.items():
        rows = sorted(
            (sample_index, position)
            for position, (row_category, sample_index) in enumerate(zip(categories, indices))
            if row_category == category
        )
        if full_mode and len(rows) != available:
            raise ValueError(f"category {category!r}: expected {available}, got {len(rows)}")
        offsets = evenly_spaced_offsets(available, SAMPLES_PER_CATEGORY)
        # In the full split, ``index`` is the category-local row index. The
        # 760-row artifact contains only the target rows plus supplements, so
        # derive the same target index values directly instead of indexing the
        # shortened local list.
        target_indices = (
            {rows[offset][0] for offset in offsets}
            if full_mode
            else set(offsets)
        )
        matched = [position for sample_index, position in rows if sample_index in target_indices]
        if len(matched) != SAMPLES_PER_CATEGORY:
            raise ValueError(
                f"category {category!r}: found {len(matched)} target rows; "
                "the local dataset is missing part of the 650 subset"
            )
        selected.extend(matched)
        selected_by_category[category] = {
            "available_in_full_split": available,
            "rows_present": len(rows),
            "selected": len(matched),
            "indices": sorted(target_indices),
            "dataset_positions": sorted(matched),
        }

    positions = sorted(selected)
    if len(positions) != N_CATEGORIES * SAMPLES_PER_CATEGORY:
        raise RuntimeError(f"expected 650 selected rows, got {len(positions)}")
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "selection": "index-sorted evenly-spaced 50 per category",
        "source_rows": len(dataset),
        "samples": len(positions),
        "samples_per_category": SAMPLES_PER_CATEGORY,
        "mode": "full-3080" if full_mode else "local-760-with-650-targets",
        "categories": selected_by_category,
        "dataset_positions": positions,
    }
    return positions, manifest


def resolve_selection(dataset: Dataset, selection: str) -> tuple[list[int], dict[str, Any]]:
    if selection == "all":
        positions = list(range(len(dataset)))
        return positions, {
            "selection": "all available rows",
            "source_rows": len(dataset),
            "samples": len(positions),
            "dataset_positions": positions,
        }

    selected, balanced_manifest = balanced_positions(dataset)
    if selection == "650":
        return selected, balanced_manifest
    if selection == "remaining":
        if len(dataset) != FULL_DATASET_SIZE:
            raise ValueError(
                "selection=remaining requires the full local 3,080-row dataset; "
                f"the current dataset contains {len(dataset)} rows"
            )
        selected_set = set(selected)
        positions = [position for position in range(len(dataset)) if position not in selected_set]
        return positions, {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "selection": "complement of deterministic 650 selection",
            "source_rows": len(dataset),
            "samples": len(positions),
            "excluded_samples": len(selected),
            "dataset_positions": positions,
        }
    raise ValueError(f"unknown selection {selection!r}")


def _first_present(row: dict[str, Any], names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def format_question(row: dict[str, Any]) -> str:
    question = str(row.get("question", "")).strip()
    options = _first_present(row, ("multi-choice options", "multi_choice_options", "options"), [])
    if not isinstance(options, (list, tuple)):
        options = [str(options)]
    choices = "\n".join(str(option).strip() for option in options)
    return (
        "You are an expert remote-sensing analyst answering an XLRS multiple-choice question.\n"
        "Inspect all provided satellite images and answer the question.\n\n"
        f"Question: {question}\n\n"
        f"Choices:\n{choices}\n\n"
        "Return only the selected uppercase option letter or letters in alphabetical order, "
        "without spaces, punctuation, or explanation (for example: A or ACD)."
    )


def resize_image(image: Any, size: int = TARGET_IMAGE_SIZE) -> Image.Image:
    if isinstance(image, Image.Image):
        converted = image.convert("RGB")
    else:
        converted = Image.fromarray(image).convert("RGB")
    return converted.resize((size, size), Image.Resampling.LANCZOS)


def extract_images(row: dict[str, Any], size: int = TARGET_IMAGE_SIZE) -> list[Image.Image]:
    images = row.get("image")
    if images:
        values = images if isinstance(images, (list, tuple)) else [images]
        return [resize_image(image, size) for image in values]
    image_paths = _first_present(row, ("image_paths", "images"), [])
    if image_paths:
        values = image_paths if isinstance(image_paths, (list, tuple)) else [image_paths]
        resized: list[Image.Image] = []
        for value in values:
            path = value.get("path") if isinstance(value, dict) else value
            if not path:
                raise ValueError("image entry has no path")
            with Image.open(path) as image:
                resized.append(resize_image(image.copy(), size))
        return resized
    raise ValueError("row has no image or image_paths field")


def image_sha256(image: Image.Image) -> str:
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def parse_answer(raw_output: str) -> str | None:
    import re

    def canonicalize(candidate: str) -> str | None:
        compact = re.sub(r"[\s,;/]+", "", candidate.strip().upper())
        if not re.fullmatch(r"[A-D]{1,4}", compact):
            return None
        if len(set(compact)) != len(compact):
            return None
        return "".join(sorted(compact))

    upper = raw_output.upper()
    wrapped = re.findall(r"<ANSWER>\s*([^<]+?)\s*</ANSWER>", upper)
    if wrapped and (answer := canonicalize(wrapped[-1])) is not None:
        return answer
    if (answer := canonicalize(upper)) is not None:
        return answer
    lines = [line.strip() for line in upper.splitlines() if line.strip()]
    for line in reversed(lines):
        candidate = re.sub(r"^(?:FINAL\s+)?ANSWER\s*:\s*", "", line)
        candidate = re.sub(r"^OPTION[S]?\s*", "", candidate)
        candidate = candidate.strip("().: ")
        if (answer := canonicalize(candidate)) is not None:
            return answer
    return None


def load_dataset(path: Path, split: str) -> Dataset:
    loaded = load_from_disk(str(path))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise KeyError(f"dataset has splits {list(loaded)}, no {split!r}")
        return loaded[split]
    if not isinstance(loaded, Dataset):
        raise TypeError(f"expected Dataset or DatasetDict, got {type(loaded).__name__}")
    return loaded


def build_model(model_path: Path, context_length: int) -> tuple[Any, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3.5-9B inference requires a CUDA GPU in this pipeline")
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        min_pixels=TARGET_IMAGE_SIZE * TARGET_IMAGE_SIZE,
        max_pixels=TARGET_IMAGE_SIZE * TARGET_IMAGE_SIZE,
    )
    processor.tokenizer.model_max_length = context_length
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    configured_context = getattr(getattr(model.config, "text_config", model.config), "max_position_embeddings", None)
    if configured_context is not None and context_length > configured_context:
        raise ValueError(
            f"requested context {context_length} exceeds model context {configured_context}"
        )
    return processor, model


def run_one(
    processor: Any,
    model: Any,
    row: dict[str, Any],
    dataset_position: int,
    context_length: int,
    image_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    images = extract_images(row, image_size)
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": format_question(row)})
    message = [{"role": "user", "content": content}]
    rendered = processor.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        add_vision_id=True,
        enable_thinking=False,
    )
    inputs = processor(
        text=[rendered],
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    model_device = next(model.parameters()).device
    inputs = {
        key: value.to(model_device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    input_length = int(inputs["input_ids"].shape[-1])
    if input_length + max_new_tokens > context_length:
        raise ValueError(
            f"sample requires {input_length} input + {max_new_tokens} output tokens, "
            f"exceeding the {context_length}-token context"
        )
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    generated_tokens = generated[:, input_length:]
    raw_output = processor.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
    prediction = parse_answer(raw_output)
    expected = str(row.get("answer", "")).strip().upper() or None
    return {
        "dataset_position": dataset_position,
        "index": int(row.get("index", -1)),
        "path": row.get("path"),
        "category": row.get("category"),
        "question": row.get("question"),
        "options": _first_present(row, ("multi-choice options", "multi_choice_options", "options"), []),
        "answer": expected,
        "prediction": prediction,
        "correct": prediction == expected if prediction is not None and expected is not None else None,
        "raw_output": raw_output,
        "input_tokens": input_length,
        "generated_tokens": int(generated_tokens.shape[-1]),
        "context_length": context_length,
        "image_count": len(images),
        "image_size": [images[0].width, images[0].height],
        "image_sizes": [[image.width, image.height] for image in images],
        "resized_image_sha256": [image_sha256(image) for image in images],
        "elapsed_seconds": time.perf_counter() - started,
        "status": "ok",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--split", default="train")
    parser.add_argument("--selection", choices=("650", "remaining", "all"), default="650")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--image-size", type=int, default=TARGET_IMAGE_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260721)
    return parser.parse_args()


def read_completed(output: Path) -> set[int]:
    completed: set[int] = set()
    if not output.exists():
        return completed
    with output.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record.get("status") == "ok":
                    completed.add(int(record["dataset_position"]))
            except (ValueError, TypeError, KeyError):
                continue
    return completed


def main() -> int:
    args = parse_args()
    if args.context_length <= 0 or args.image_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("context, image size, and max_new_tokens must be positive")
    if args.context_length != CONTEXT_LENGTH:
        raise ValueError(f"this experiment requires context_length={CONTEXT_LENGTH}")
    if args.image_size != TARGET_IMAGE_SIZE:
        raise ValueError(f"this experiment requires image_size={TARGET_IMAGE_SIZE}")
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"output already exists; pass --resume to continue: {args.output}")
    Image.MAX_IMAGE_PIXELS = None
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = load_dataset(args.data_path, args.split)
    positions, selection_manifest = resolve_selection(dataset, args.selection)
    manifest_path = args.selection_manifest or args.output.with_suffix(".selection.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(selection_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = read_completed(args.output) if args.resume else set()
    todo = [position for position in positions if position not in completed]
    print(
        json.dumps(
            {
                "data_path": str(args.data_path),
                "model_path": str(args.model_path),
                "selection": args.selection,
                "available_rows": len(dataset),
                "selected_rows": len(positions),
                "todo_rows": len(todo),
                "context_length": args.context_length,
                "image_size": [args.image_size, args.image_size],
                "output": str(args.output),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not todo:
        return 0

    processor, model = build_model(args.model_path, args.context_length)
    with args.output.open("a", encoding="utf-8") as handle:
        for ordinal, dataset_position in enumerate(todo, start=1):
            row = dataset[dataset_position]
            try:
                record = run_one(
                    processor,
                    model,
                    row,
                    dataset_position,
                    args.context_length,
                    args.image_size,
                    args.max_new_tokens,
                )
            except Exception as exc:  # preserve per-row diagnostics and continue
                record = {
                    "dataset_position": dataset_position,
                    "index": int(row.get("index", -1)),
                    "path": row.get("path"),
                    "category": row.get("category"),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"completed {ordinal}/{len(todo)} dataset_position={dataset_position} "
                f"status={record['status']} prediction={record.get('prediction')}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted by operator", file=sys.stderr, flush=True)
        raise SystemExit(130)
