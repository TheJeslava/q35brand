#!/usr/bin/env python3
"""Core components for the independent GeoBrain XLRS pipeline."""

from __future__ import annotations

from collections import Counter
import colorsys
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont


Image.MAX_IMAGE_PIXELS = None

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = WORKSPACE / "data" / "XLRS-Bench-lite-3080"
DEFAULT_MODEL_PATH = WORKSPACE / "checkpoints" / "Qwen3.5-9B"
DEFAULT_SAM_CHECKPOINT = WORKSPACE / "checkpoints" / "SAM3" / "sam3.pt"
DEFAULT_STAGE0_PREFIX = Path(__file__).resolve().parent / "prefix1.txt"
DEFAULT_FINAL_SPEC = WORKSPACE / "describeprompt1.md"

CONTEXT_LENGTH = 16_384
GLOBAL_MAX_SIDE = 1024
EVIDENCE_MAX_SIDE = 1024
EXPAND_FRACTION = 0.10
FULL_DATASET_SIZE = 3_080
BALANCED_650_SAMPLES_PER_CATEGORY = 50

OLUC_CATEGORY = "Land use classification/Overall Land use classification"
SINGLE_ANSWER_PROMPT = (
    "Only respond with the letter corresponding to the correct answer (A, B, C, D)."
)
MULTIPLE_ANSWER_PROMPT = (
    "Only respond with the letter(s) corresponding to the correct answer(s) "
    "(A, B, C, D), with multiple choices separated by spaces."
)
GLOBAL_THUMBNAIL_PROMPT = "This is a global thumbnail of the question image."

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


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_sha256(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return sha256_bytes(buffer.getvalue())


def save_png(image: Image.Image, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="PNG", optimize=False)
    return {
        "path": str(path),
        "size_wh": list(image.size),
        "sha256": sha256_file(path),
    }


def evenly_spaced_offsets(total: int, count: int) -> list[int]:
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
        raise RuntimeError(f"selection offsets are not unique: {offsets}")
    return offsets


def balanced_positions(
    categories: Sequence[Any],
    indices: Sequence[Any],
    samples_per_category: int,
) -> tuple[list[int], dict[str, Any]]:
    if len(categories) != len(indices):
        raise ValueError("category and index columns have different lengths")
    observed = Counter(str(category) for category in categories)
    if set(observed) != set(CATEGORY_COUNTS):
        raise ValueError(
            "unexpected XLRS categories: "
            f"expected={sorted(CATEGORY_COUNTS)}, observed={sorted(observed)}"
        )
    selected: list[int] = []
    category_manifest: dict[str, Any] = {}
    for category, expected_count in CATEGORY_COUNTS.items():
        rows = sorted(
            (int(indices[position]), position)
            for position, value in enumerate(categories)
            if str(value) == category
        )
        if len(rows) != expected_count:
            raise ValueError(
                f"category {category!r}: expected {expected_count}, got {len(rows)}"
            )
        offsets = evenly_spaced_offsets(len(rows), samples_per_category)
        positions = [rows[offset][1] for offset in offsets]
        selected.extend(positions)
        category_manifest[category] = {
            "available": len(rows),
            "selected": samples_per_category,
            "category_sorted_offsets": offsets,
            "indices": [rows[offset][0] for offset in offsets],
            "dataset_positions": positions,
        }
    selected = sorted(selected)
    return selected, {
        "selection": "category-index-sorted evenly spaced sampling",
        "samples_per_category": samples_per_category,
        "category_count": len(CATEGORY_COUNTS),
        "samples": len(selected),
        "dataset_positions": selected,
        "categories": category_manifest,
    }


def normalize_options(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("multi-choice options must be a list or tuple")
    options = [str(option).strip() for option in value]
    if not options or any(not option for option in options):
        raise ValueError("multi-choice options must be non-empty strings")
    return options


def build_stage0_prompt(prefix: str, question: str, options: Sequence[str]) -> str:
    question = str(question).strip()
    if not question:
        raise ValueError("question is empty")
    normalized = normalize_options(options)
    return (
        f"{prefix.rstrip()}\n{question}\n\nOptions:\n"
        + "\n".join(normalized)
    )


EXPLICIT_BOUNDING_BOX_PATTERN = re.compile(
    r"bounding\s*box\s*:\s*\[\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)


def explicit_bounding_boxes(question: str) -> list[list[float]]:
    return [
        [float(value) for value in match.groups()]
        for match in EXPLICIT_BOUNDING_BOX_PATTERN.finditer(str(question))
    ]


def build_stage0_retry_prompt(original_prompt: str, errors: Sequence[str]) -> str:
    details = "\n".join(f"- {error}" for error in errors)
    return (
        f"{original_prompt.rstrip()}\n\n"
        "Correction notice for the JSON response:\n"
        f"{details}\n\n"
        "Return a corrected JSON object that satisfies the original specification. "
        "BX may be used only when the question explicitly supplies a usable numeric "
        "bounding box; never invent placeholder coordinates. A TH operation must name "
        "at least one non-empty requested object. If the task only needs a broader region "
        "localized for attribute or risk analysis and there is no distinct requested "
        "object, replace the empty TH operation with YP and keep that region. Return only "
        "the JSON object. A single TH operation may use only one source image. If a task "
        "needs evidence from multiple source images, split it into one TH operation per "
        "image, with each operation naming only that image's region and objects."
    )


def is_degenerate_box(box: Any) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if not all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in box
    ):
        return False
    return abs(float(box[2]) - float(box[0])) < 1 or abs(
        float(box[3]) - float(box[1])
    ) < 1


OPERATION_TARGET_KEYS = {
    "BX": {"bounding_box"},
    "TH": {"region", "objects"},
    "YP": {"region"},
    "WR": {"scope"},
}


def validate_stage0_payload(value: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, dict):
        return ["root is not an object"]
    if set(value) != {"operations", "conclusion"}:
        errors.append("root keys must be exactly operations and conclusion")
    operations = value.get("operations")
    if not isinstance(operations, list) or not operations:
        errors.append("operations must be a non-empty array")
    else:
        for index, operation in enumerate(operations):
            label = f"operations[{index}]"
            if not isinstance(operation, dict):
                errors.append(f"{label} is not an object")
                continue
            if set(operation) != {"code", "description", "target"}:
                errors.append(f"{label} has incorrect keys")
            code = operation.get("code")
            if code not in OPERATION_TARGET_KEYS:
                errors.append(f"{label}.code is invalid")
            description = operation.get("description")
            if not isinstance(description, str) or not description.strip():
                errors.append(f"{label}.description is empty")
            target = operation.get("target")
            if not isinstance(target, dict):
                errors.append(f"{label}.target is not an object")
                continue
            if code in OPERATION_TARGET_KEYS and set(target) != OPERATION_TARGET_KEYS[code]:
                errors.append(f"{label}.target keys do not match code {code}")
                continue
            if code == "BX":
                box = target.get("bounding_box")
                if not isinstance(box, list) or len(box) != 4 or not all(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in box
                ):
                    errors.append(f"{label}.target.bounding_box is invalid")
            elif code == "TH":
                region = target.get("region")
                objects = target.get("objects")
                if not isinstance(region, str) or not region.strip():
                    errors.append(f"{label}.target.region is empty")
                if not isinstance(objects, list) or not objects or not all(
                    isinstance(item, str) and item.strip() for item in objects
                ):
                    errors.append(f"{label}.target.objects is invalid")
            elif code == "YP":
                region = target.get("region")
                if not isinstance(region, str) or not region.strip():
                    errors.append(f"{label}.target.region is empty")
            elif code == "WR" and target.get("scope") != "entire image":
                errors.append(f"{label}.target.scope must be 'entire image'")
    conclusion = value.get("conclusion")
    if not isinstance(conclusion, dict):
        errors.append("conclusion is not an object")
    else:
        if set(conclusion) != {"code", "description"}:
            errors.append("conclusion has incorrect keys")
        if conclusion.get("code") != "CO":
            errors.append("conclusion.code must be CO")
        description = conclusion.get("description")
        if not isinstance(description, str) or not description.strip():
            errors.append("conclusion.description is empty")
    return errors


def validate_stage0_against_question(value: Any, question: str) -> list[str]:
    if not isinstance(value, dict) or not isinstance(value.get("operations"), list):
        return []
    supplied_boxes = explicit_bounding_boxes(question)
    errors: list[str] = []
    for index, operation in enumerate(value["operations"]):
        if not isinstance(operation, dict):
            continue
        if operation.get("code") == "TH":
            target = operation.get("target")
            if isinstance(target, dict):
                parts = [str(target.get("region", ""))]
                objects = target.get("objects")
                if isinstance(objects, list):
                    parts.extend(str(item) for item in objects)
                if len(referenced_image_indices(" ".join(parts))) > 1:
                    errors.append(
                        f"operations[{index}] is a TH operation spanning multiple source "
                        "images; split it into one TH operation per image"
                    )
            continue
        if operation.get("code") != "BX":
            continue
        label = f"operations[{index}].target.bounding_box"
        target = operation.get("target")
        box = target.get("bounding_box") if isinstance(target, dict) else None
        if is_degenerate_box(box):
            continue
        if not supplied_boxes:
            errors.append(
                f"{label} uses BX although the question supplies no numeric bounding box"
            )
            continue
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            numeric_box = [float(value) for value in box]
        except (TypeError, ValueError):
            continue
        if not any(
            all(math.isclose(actual, expected) for actual, expected in zip(numeric_box, supplied))
            for supplied in supplied_boxes
        ):
            errors.append(
                f"{label} does not match a bounding box explicitly supplied by the question"
            )
    return errors


def parse_stage0_output(raw_output: str) -> tuple[Any, str | None, list[str]]:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        return None, f"{type(exc).__name__}: {exc}", []
    return parsed, None, validate_stage0_payload(parsed)


def canonical_answer(candidate: str) -> str | None:
    compact = re.sub(r"[\s,;/]+", "", candidate.strip().upper())
    if not re.fullmatch(r"[A-D]{1,4}", compact):
        return None
    if len(set(compact)) != len(compact):
        return None
    return "".join(sorted(compact))


def parse_answer(raw_output: str) -> str | None:
    upper = raw_output.upper()
    wrapped = re.findall(r"<ANSWER>\s*([^<]+?)\s*</ANSWER>", upper)
    if wrapped and (answer := canonical_answer(wrapped[-1])) is not None:
        return answer
    if (answer := canonical_answer(upper)) is not None:
        return answer
    lines = [line.strip() for line in upper.splitlines() if line.strip()]
    for line in reversed(lines):
        candidate = re.sub(r"^(?:FINAL\s+)?ANSWER\s*:\s*", "", line)
        candidate = re.sub(r"^OPTION[S]?\s*", "", candidate)
        candidate = candidate.strip("().: ")
        if (answer := canonical_answer(candidate)) is not None:
            return answer
    return None


def resize_longest(
    image: Image.Image, max_side: int
) -> tuple[Image.Image, dict[str, Any]]:
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    source = image.convert("RGB")
    width, height = source.size
    longest = max(width, height)
    if longest <= max_side:
        return source.copy(), {
            "resized": False,
            "source_size_wh": [width, height],
            "output_size_wh": [width, height],
            "scale_x": 1.0,
            "scale_y": 1.0,
        }
    scale = max_side / longest
    output_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    output = source.resize(output_size, Image.Resampling.LANCZOS)
    return output, {
        "resized": True,
        "source_size_wh": [width, height],
        "output_size_wh": list(output_size),
        "scale_x": output_size[0] / width,
        "scale_y": output_size[1] / height,
    }


def _fit_size(width: int, height: int, bound_width: int, bound_height: int) -> tuple[int, int]:
    scale = min(bound_width / width, bound_height / height, 1.0)
    return max(1, round(width * scale)), max(1, round(height * scale))


def build_global_thumbnail(
    images: Sequence[Image.Image], max_side: int = GLOBAL_MAX_SIDE
) -> tuple[Image.Image, list[dict[str, Any]]]:
    if not images:
        raise ValueError("sample has no images")
    rgb_images = [image.convert("RGB") for image in images]
    if len(rgb_images) == 1:
        thumbnail, resize_meta = resize_longest(rgb_images[0], max_side)
        width, height = thumbnail.size
        return thumbnail, [
            {
                "image_index": 0,
                "source_size_wh": list(rgb_images[0].size),
                "canvas_content_box_xyxy": [0, 0, width, height],
                "scale_x": resize_meta["scale_x"],
                "scale_y": resize_meta["scale_y"],
            }
        ]

    count = len(rgb_images)
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    gap = 8
    label_height = 24
    tile_width = max(1, (max_side - gap * (columns + 1)) // columns)
    tile_height = max(1, (max_side - gap * (rows + 1)) // rows)
    image_height_bound = max(1, tile_height - label_height)
    canvas = Image.new("RGB", (max_side, max_side), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    layouts: list[dict[str, Any]] = []
    for image_index, source in enumerate(rgb_images):
        row, column = divmod(image_index, columns)
        tile_x = gap + column * (tile_width + gap)
        tile_y = gap + row * (tile_height + gap)
        output_width, output_height = _fit_size(
            source.width, source.height, tile_width, image_height_bound
        )
        resized = source.resize(
            (output_width, output_height), Image.Resampling.LANCZOS
        )
        content_x = tile_x + (tile_width - output_width) // 2
        content_y = tile_y + label_height + (image_height_bound - output_height) // 2
        canvas.paste(resized, (content_x, content_y))
        label = f"Image {image_index + 1}"
        draw.rectangle(
            (tile_x, tile_y, tile_x + tile_width, tile_y + label_height - 2),
            fill=(245, 245, 245),
        )
        draw.text((tile_x + 5, tile_y + 5), label, fill=(0, 0, 0), font=font)
        layouts.append(
            {
                "image_index": image_index,
                "source_size_wh": list(source.size),
                "canvas_content_box_xyxy": [
                    content_x,
                    content_y,
                    content_x + output_width,
                    content_y + output_height,
                ],
                "scale_x": output_width / source.width,
                "scale_y": output_height / source.height,
            }
        )
    return canvas, layouts


def clamp_box(box: Sequence[float], width: int, height: int) -> list[float]:
    if len(box) != 4:
        raise ValueError("box must contain four values")
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError(f"box is empty after clamping: {[x1, y1, x2, y2]}")
    return [x1, y1, x2, y2]


def integer_crop_box(box: Sequence[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = clamp_box(box, width, height)
    result = [
        max(0, math.floor(x1)),
        max(0, math.floor(y1)),
        min(width, math.ceil(x2)),
        min(height, math.ceil(y2)),
    ]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"integer crop box is empty: {result}")
    return result


def expand_box(
    box: Sequence[float], width: int, height: int, fraction: float
) -> list[float]:
    if fraction < 0:
        raise ValueError("expand fraction must be non-negative")
    x1, y1, x2, y2 = clamp_box(box, width, height)
    delta_x = (x2 - x1) * fraction
    delta_y = (y2 - y1) * fraction
    return clamp_box(
        [x1 - delta_x, y1 - delta_y, x2 + delta_x, y2 + delta_y],
        width,
        height,
    )


def crop_and_limit(
    image: Image.Image, box: Sequence[float], max_side: int
) -> tuple[Image.Image, dict[str, Any]]:
    integer_box = integer_crop_box(box, image.width, image.height)
    crop = image.convert("RGB").crop(tuple(integer_box))
    processed, resize_meta = resize_longest(crop, max_side)
    return processed, {
        "crop_box_xyxy": integer_box,
        "crop_size_wh": list(crop.size),
        "resize": resize_meta,
    }


def _intersection_area(first: Sequence[float], second: Sequence[float]) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def map_thumbnail_box_to_source(
    box: Sequence[float], layouts: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    if not layouts:
        raise ValueError("thumbnail layout is empty")
    best_layout = max(
        layouts,
        key=lambda layout: _intersection_area(box, layout["canvas_content_box_xyxy"]),
    )
    overlap = _intersection_area(box, best_layout["canvas_content_box_xyxy"])
    if overlap <= 0:
        raise ValueError("localized box does not overlap any source-image tile")
    tile_x1, tile_y1, tile_x2, tile_y2 = best_layout["canvas_content_box_xyxy"]
    clipped = [
        max(float(box[0]), tile_x1),
        max(float(box[1]), tile_y1),
        min(float(box[2]), tile_x2),
        min(float(box[3]), tile_y2),
    ]
    source_width, source_height = best_layout["source_size_wh"]
    source_box = clamp_box(
        [
            (clipped[0] - tile_x1) / best_layout["scale_x"],
            (clipped[1] - tile_y1) / best_layout["scale_y"],
            (clipped[2] - tile_x1) / best_layout["scale_x"],
            (clipped[3] - tile_y1) / best_layout["scale_y"],
        ],
        source_width,
        source_height,
    )
    return {
        "image_index": int(best_layout["image_index"]),
        "thumbnail_box_xyxy": [float(value) for value in box],
        "thumbnail_box_clipped_to_tile_xyxy": clipped,
        "source_box_xyxy": source_box,
        "tile_overlap_pixels": overlap,
    }


ORDINAL_IMAGE_PATTERNS = [
    (0, (r"\bfirst image\b", r"\bimage\s*1\b", r"\bleft image\b")),
    (1, (r"\bsecond image\b", r"\bimage\s*2\b", r"\bright image\b")),
    (2, (r"\bthird image\b", r"\bimage\s*3\b")),
    (3, (r"\bfourth image\b", r"\bimage\s*4\b")),
]


def referenced_image_indices(text: str) -> set[int]:
    lowered = str(text).lower()
    indices = {
        index
        for index, patterns in ORDINAL_IMAGE_PATTERNS
        if any(re.search(pattern, lowered) for pattern in patterns)
    }
    if re.search(r"\b(?:both|two) images\b", lowered):
        indices.update((0, 1))
    return indices


def resolve_image_index(text: str, image_count: int) -> tuple[int, str]:
    if image_count <= 0:
        raise ValueError("image_count must be positive")
    if image_count == 1:
        return 0, "single-image sample"
    lowered = text.lower()
    for index, patterns in ORDINAL_IMAGE_PATTERNS:
        if index < image_count and any(re.search(pattern, lowered) for pattern in patterns):
            return index, f"matched ordinal reference for image {index + 1}"
    return 0, "no explicit image reference; defaulted to first image"


def select_region_candidate_for_layout(
    region_call: dict[str, Any],
    layouts: Sequence[dict[str, Any]],
    region_prompt: str,
) -> dict[str, Any]:
    if not layouts:
        raise ValueError("thumbnail layout is empty")
    candidates = region_call.get("top_candidates")
    if not isinstance(candidates, list) or not candidates:
        selected = region_call.get("selected")
        candidates = [selected] if isinstance(selected, dict) else []
    expected_index, resolution_reason = resolve_image_index(
        region_prompt, len(layouts)
    )
    explicit_image_reference = (
        len(layouts) == 1 or resolution_reason.startswith("matched ordinal reference")
    )
    eligible_layouts = (
        [layouts[expected_index]] if explicit_image_reference else list(layouts)
    )
    for rank, candidate in enumerate(candidates, start=1):
        box = candidate.get("box_xyxy") if isinstance(candidate, dict) else None
        if not isinstance(box, list) or len(box) != 4:
            continue
        overlaps = [
            _intersection_area(box, layout["canvas_content_box_xyxy"])
            for layout in eligible_layouts
        ]
        if max(overlaps, default=0.0) <= 0:
            continue
        result = dict(region_call)
        result.update(
            {
                "model_top_selected": region_call.get("selected"),
                "selected": candidate,
                "selected_candidate_rank": rank,
                "candidate_selection_reason": (
                    f"highest-ranked candidate overlapping image {expected_index + 1}"
                    if explicit_image_reference
                    else "highest-ranked candidate overlapping a source-image tile"
                ),
                "requested_image_index": expected_index,
                "requested_image_resolution_reason": resolution_reason,
            }
        )
        return result
    raise ValueError(
        "no retained SAM3 candidate overlaps the requested source-image tile"
    )


def distinct_colors(count: int) -> list[tuple[int, int, int]]:
    if count <= 0:
        return []
    colors: list[tuple[int, int, int]] = []
    for index in range(count):
        red, green, blue = colorsys.hsv_to_rgb(index / count, 0.85, 0.95)
        colors.append((round(red * 255), round(green * 255), round(blue * 255)))
    return colors


def annotate_boxes(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    colors: Sequence[tuple[int, int, int]],
) -> Image.Image:
    if len(boxes) != len(colors):
        raise ValueError("box and color counts differ")
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    line_width = max(2, round(max(result.size) / 256))
    for box, color in zip(boxes, colors):
        clipped = clamp_box(box, result.width, result.height)
        draw.rectangle(tuple(clipped), outline=color, width=line_width)
    return result


def answer_output_prompt(category: str) -> str:
    return MULTIPLE_ANSWER_PROMPT if category == OLUC_CATEGORY else SINGLE_ANSWER_PROMPT


def build_final_content_manifest(
    row: dict[str, Any], evidence_record: dict[str, Any]
) -> list[dict[str, Any]]:
    question = str(row.get("question", "")).strip()
    options = normalize_options(row.get("multi-choice options"))
    category = str(row.get("category", "")).strip()
    if not question or not category:
        raise ValueError("question and category must not be empty")
    global_artifact = evidence_record.get("global_thumbnail")
    if not isinstance(global_artifact, dict) or not global_artifact.get("path"):
        raise ValueError("evidence record has no global thumbnail")

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": f"Question: {question}\n\nOptions:\n" + "\n".join(options),
        },
        {"type": "text", "text": GLOBAL_THUMBNAIL_PROMPT},
        {"type": "image", "path": str(global_artifact["path"])},
    ]
    evidence_number = 0
    for operation in evidence_record.get("operations", []):
        code = operation.get("code")
        if code == "WR":
            continue
        if code == "BX" and operation.get("ignored_reason") == "degenerate_bx":
            continue
        if code not in {"BX", "YP", "TH"}:
            raise ValueError(f"unsupported final evidence code: {code!r}")
        if operation.get("status") != "ok":
            raise ValueError(
                f"operation {operation.get('operation_index')} is not ok: "
                f"{operation.get('error')}"
            )
        evidence_number += 1
        evidence_id = f"E{evidence_number:02d}"
        description = str(operation.get("description", "")).strip()
        target = operation.get("target")
        if not description or not isinstance(target, dict):
            raise ValueError("evidence operation is missing description or target")
        if code == "BX":
            text = "\n".join(
                [
                    f"Evidence {evidence_id}",
                    "",
                    "Instruction:",
                    description,
                    "",
                    "Source bounding box:",
                    json.dumps(target["bounding_box"], ensure_ascii=False),
                    "",
                    "The following image shows the corresponding bounding-box region.",
                ]
            )
        elif code == "YP":
            text = "\n".join(
                [
                    f"Evidence {evidence_id}",
                    "",
                    "Instruction:",
                    description,
                    "",
                    "Requested region:",
                    str(target["region"]).strip(),
                    "",
                    "The following image shows the requested region.",
                ]
            )
        else:
            object_lines = [f"- {str(obj).strip()}" for obj in target["objects"]]
            text = "\n".join(
                [
                    f"Evidence {evidence_id}",
                    "",
                    "Instruction:",
                    description,
                    "",
                    "Broader region:",
                    str(target["region"]).strip(),
                    "",
                    "Requested objects:",
                    *object_lines,
                    "",
                    "The following image shows the localized objects in the requested region.",
                ]
            )
        artifact = operation.get("evidence_image")
        if not isinstance(artifact, dict) or not artifact.get("path"):
            raise ValueError(f"{code} operation has no evidence image")
        content.extend(
            [
                {"type": "text", "text": text},
                {"type": "image", "path": str(artifact["path"])},
            ]
        )

    stage0 = evidence_record.get("stage0")
    conclusion = stage0.get("conclusion") if isinstance(stage0, dict) else None
    if not isinstance(conclusion, dict) or conclusion.get("code") != "CO":
        raise ValueError("evidence record has no valid CO conclusion")
    conclusion_description = str(conclusion.get("description", "")).strip()
    if not conclusion_description:
        raise ValueError("CO description is empty")
    final_text = "\n".join(
        [
            "Evidence integration instruction:",
            conclusion_description,
            "",
            "Answer the original multiple-choice question using the evidence above.",
            "",
            answer_output_prompt(category),
        ]
    )
    content.append({"type": "text", "text": final_text})
    return content


def materialize_content(
    content_manifest: Sequence[dict[str, Any]], base_dir: Path
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    content: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for item in content_manifest:
        if item.get("type") == "text":
            content.append({"type": "text", "text": str(item["text"])})
        elif item.get("type") == "image":
            path = Path(str(item["path"]))
            resolved = path if path.is_absolute() else base_dir / path
            with Image.open(resolved) as source:
                image = source.convert("RGB").copy()
            images.append(image)
            content.append({"type": "image", "image": image})
        else:
            raise ValueError(f"unknown content item type: {item.get('type')!r}")
    return content, images


class Qwen35Runner:
    def __init__(self, model_path: Path, context_length: int = CONTEXT_LENGTH):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen3.5-9B inference requires CUDA")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True
        )
        self.processor.tokenizer.model_max_length = context_length
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(model_path),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.context_length = context_length

    def generate(
        self,
        content: list[dict[str, Any]],
        max_new_tokens: int,
        add_vision_id: bool,
    ) -> dict[str, Any]:
        messages = [{"role": "user", "content": content}]
        rendered = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            add_vision_id=add_vision_id,
            enable_thinking=False,
        )
        images = [item["image"] for item in content if item.get("type") == "image"]
        processor_kwargs: dict[str, Any] = {
            "text": [rendered],
            "return_tensors": "pt",
            "padding": True,
            "truncation": False,
        }
        if images:
            processor_kwargs["images"] = images
        inputs = self.processor(**processor_kwargs)
        device = next(self.model.parameters()).device
        inputs = {
            key: value.to(device) if self.torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        input_length = int(inputs["input_ids"].shape[-1])
        if input_length + max_new_tokens > self.context_length:
            raise ValueError(
                f"input {input_length} + output {max_new_tokens} exceeds "
                f"context {self.context_length}"
            )
        started = time.perf_counter()
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        new_tokens = generated[:, input_length:]
        raw_output = self.processor.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()
        return {
            "raw_output": raw_output,
            "rendered_prompt": rendered,
            "input_tokens": input_length,
            "generated_tokens": int(new_tokens.shape[-1]),
            "image_count": len(images),
            "image_sizes_wh": [list(image.size) for image in images],
            "elapsed_seconds": time.perf_counter() - started,
            "thinking_enabled": False,
            "decoding": "greedy",
            "max_new_tokens": max_new_tokens,
            "context_length": self.context_length,
        }

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        gc.collect()
        self.torch.cuda.empty_cache()


class Sam3TextLocalizer:
    def __init__(
        self,
        checkpoint_path: Path,
        confidence_threshold: float = 0.0,
        device: str = "cuda",
    ):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("SAM3 CUDA inference requested but CUDA is unavailable")
        self.torch = torch
        self.device = device
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            device=device,
            eval_mode=True,
        )
        self.processor = Sam3Processor(
            self.model,
            device=device,
            confidence_threshold=confidence_threshold,
        )
        self.confidence_threshold = confidence_threshold

    def locate(self, image: Image.Image, prompt: str) -> dict[str, Any]:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("SAM3 text prompt is empty")
        started = time.perf_counter()
        autocast_enabled = self.device == "cuda"
        with self.torch.autocast(
            device_type=self.device,
            dtype=self.torch.bfloat16,
            enabled=autocast_enabled,
        ):
            state = self.processor.set_image(image.convert("RGB"))
            output = self.processor.set_text_prompt(prompt=prompt, state=state)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        boxes = output["boxes"].detach().float().cpu().tolist()
        scores = output["scores"].detach().float().cpu().tolist()
        candidates = sorted(
            (
                {
                    "box_xyxy": [float(value) for value in box],
                    "score": float(score),
                }
                for box, score in zip(boxes, scores)
            ),
            key=lambda candidate: candidate["score"],
            reverse=True,
        )
        if not candidates:
            raise RuntimeError(f"SAM3 returned no candidate for prompt {prompt!r}")
        return {
            "prompt": prompt,
            "image_size_wh": list(image.size),
            "confidence_threshold": self.confidence_threshold,
            "candidate_count": len(candidates),
            "selected": candidates[0],
            "top_candidates": candidates[:10],
            "elapsed_seconds": time.perf_counter() - started,
        }

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        gc.collect()
        self.torch.cuda.empty_cache()


def _artifact_relative(artifact: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    result = dict(artifact)
    result["path"] = str(Path(result["path"]).resolve().relative_to(base_dir.resolve()))
    return result


def execute_evidence(
    *,
    row: dict[str, Any],
    dataset_position: int,
    stage0_payload: dict[str, Any],
    localizer: Any,
    run_dir: Path,
    global_max_side: int = GLOBAL_MAX_SIDE,
    evidence_max_side: int = EVIDENCE_MAX_SIDE,
    expand_fraction: float = EXPAND_FRACTION,
) -> dict[str, Any]:
    started = time.perf_counter()
    raw_images = row.get("image")
    if not isinstance(raw_images, (list, tuple)) or not raw_images:
        raise ValueError("dataset row has no image sequence")
    images = [image.convert("RGB") for image in raw_images]
    sample_dir = run_dir / "evidence" / f"{dataset_position:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    global_thumbnail, layouts = build_global_thumbnail(images, global_max_side)
    global_artifact = _artifact_relative(
        save_png(global_thumbnail, sample_dir / "global_thumbnail.png"), run_dir
    )
    operation_records: list[dict[str, Any]] = []
    for operation_index, operation in enumerate(stage0_payload["operations"]):
        code = operation["code"]
        record: dict[str, Any] = {
            "operation_index": operation_index,
            "code": code,
            "description": operation["description"],
            "target": operation["target"],
        }
        if code == "WR":
            record.update({"status": "skipped", "reason": "WR has no evidence operation"})
            operation_records.append(record)
            continue
        if code == "BX" and is_degenerate_box(operation["target"]["bounding_box"]):
            record.update(
                {
                    "status": "skipped",
                    "ignored_reason": "degenerate_bx",
                    "reason": "Degenerate BX is treated as absent",
                    "sam_calls": [],
                }
            )
            operation_records.append(record)
            continue
        try:
            if code == "BX":
                resolver_text = (
                    f"{operation['description']} {row.get('question', '')}"
                )
                image_index, resolution_reason = resolve_image_index(
                    resolver_text, len(images)
                )
                source = images[image_index]
                source_box = clamp_box(
                    operation["target"]["bounding_box"], source.width, source.height
                )
                evidence_image, crop_meta = crop_and_limit(
                    source, source_box, evidence_max_side
                )
                artifact = _artifact_relative(
                    save_png(
                        evidence_image,
                        sample_dir / f"op_{operation_index:02d}_BX.png",
                    ),
                    run_dir,
                )
                record.update(
                    {
                        "status": "ok",
                        "source_image_index": image_index,
                        "source_image_resolution_reason": resolution_reason,
                        "source_image_size_wh": list(source.size),
                        "source_box_xyxy": source_box,
                        "crop": crop_meta,
                        "evidence_image": artifact,
                        "sam_calls": [],
                    }
                )
            elif code in {"YP", "TH"}:
                region_prompt = str(operation["target"]["region"]).strip()
                region_call = localizer.locate(global_thumbnail, region_prompt)
                region_call = select_region_candidate_for_layout(
                    region_call, layouts, region_prompt
                )
                mapped = map_thumbnail_box_to_source(
                    region_call["selected"]["box_xyxy"], layouts
                )
                image_index = mapped["image_index"]
                source = images[image_index]
                expanded = expand_box(
                    mapped["source_box_xyxy"],
                    source.width,
                    source.height,
                    expand_fraction,
                )
                region_crop, crop_meta = crop_and_limit(
                    source, expanded, evidence_max_side
                )
                region_crop_artifact = _artifact_relative(
                    save_png(
                        region_crop,
                        sample_dir / f"op_{operation_index:02d}_{code}_region_crop.png",
                    ),
                    run_dir,
                )
                record.update(
                    {
                        "region_localization": region_call,
                        "region_mapping": mapped,
                        "source_image_index": image_index,
                        "source_image_size_wh": list(source.size),
                        "expanded_source_box_xyxy": expanded,
                        "expand_fraction_per_side": expand_fraction,
                        "crop": crop_meta,
                        "region_crop": region_crop_artifact,
                    }
                )
                if code == "YP":
                    record.update(
                        {
                            "status": "ok",
                            "evidence_image": region_crop_artifact,
                            "sam_calls": [
                                {
                                    "purpose": "region_localization",
                                    **region_call,
                                }
                            ],
                        }
                    )
                else:
                    objects = [str(value).strip() for value in operation["target"]["objects"]]
                    colors = distinct_colors(len(objects))
                    boxes: list[list[float]] = []
                    object_calls: list[dict[str, Any]] = []
                    for object_index, (object_prompt, color) in enumerate(
                        zip(objects, colors)
                    ):
                        call = localizer.locate(region_crop, object_prompt)
                        selected_box = clamp_box(
                            call["selected"]["box_xyxy"],
                            region_crop.width,
                            region_crop.height,
                        )
                        boxes.append(selected_box)
                        object_calls.append(
                            {
                                "purpose": "object_localization",
                                "object_index": object_index,
                                "object": object_prompt,
                                "color_rgb": list(color),
                                "selected_box_xyxy": selected_box,
                                **call,
                            }
                        )
                    if len(object_calls) != len(objects):
                        raise RuntimeError("TH SAM3 call count differs from object count")
                    annotated = annotate_boxes(region_crop, boxes, colors)
                    artifact = _artifact_relative(
                        save_png(
                            annotated,
                            sample_dir / f"op_{operation_index:02d}_TH_annotated.png",
                        ),
                        run_dir,
                    )
                    record.update(
                        {
                            "status": "ok",
                            "evidence_image": artifact,
                            "object_localizations": object_calls,
                            "object_count": len(objects),
                            "object_sam_call_count": len(object_calls),
                            "sam_calls": [
                                {"purpose": "region_localization", **region_call},
                                *object_calls,
                            ],
                        }
                    )
            else:
                raise ValueError(f"unsupported operation code: {code!r}")
        except Exception as exc:
            record.update(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        operation_records.append(record)

    failed = [
        record
        for record in operation_records
        if record.get("status") == "error"
    ]
    return {
        "dataset_position": dataset_position,
        "index": int(row.get("index", -1)),
        "path": row.get("path"),
        "category": row.get("category"),
        "question": row.get("question"),
        "source_image_count": len(images),
        "source_image_sizes_wh": [list(image.size) for image in images],
        "global_thumbnail": global_artifact,
        "global_thumbnail_layout": layouts,
        "stage0": stage0_payload,
        "operations": operation_records,
        "actionable_operation_count": sum(
            record.get("status") == "ok" for record in operation_records
        ),
        "failed_operation_count": len(failed),
        "elapsed_seconds": time.perf_counter() - started,
        "status": "error" if failed else "ok",
        "error": (
            "; ".join(
                f"op {record['operation_index']}: {record.get('error')}"
                for record in failed
            )
            if failed
            else None
        ),
    }


def load_latest_jsonl(path: Path) -> tuple[dict[int, dict[str, Any]], int, int]:
    records: dict[int, dict[str, Any]] = {}
    valid_lines = 0
    invalid_lines = 0
    if not path.exists():
        return records, valid_lines, invalid_lines
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                position = int(record["dataset_position"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                invalid_lines += 1
                continue
            records[position] = record
            valid_lines += 1
    return records, valid_lines, invalid_lines


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def summarize_final_records(
    records: dict[int, dict[str, Any]], expected_positions: Sequence[int]
) -> dict[str, Any]:
    expected = set(int(position) for position in expected_positions)
    selected = [records[position] for position in expected_positions if position in records]
    statuses = Counter(str(record.get("status", "missing")) for record in selected)
    ok = [record for record in selected if record.get("status") == "ok"]
    parsed = [record for record in ok if record.get("prediction") is not None]
    scored = [record for record in ok if isinstance(record.get("correct"), bool)]
    categories: dict[str, Any] = {}
    for category in sorted({str(record.get("category")) for record in ok}):
        values = [record for record in ok if str(record.get("category")) == category]
        category_scored = [
            record for record in values if isinstance(record.get("correct"), bool)
        ]
        correct = sum(bool(record["correct"]) for record in category_scored)
        categories[category] = {
            "ok": len(values),
            "parsed_predictions": sum(
                record.get("prediction") is not None for record in values
            ),
            "scored": len(category_scored),
            "correct": correct,
            "accuracy": correct / len(values) if values else None,
            "parsed_accuracy": (
                correct / len(category_scored) if category_scored else None
            ),
        }
    correct = sum(bool(record["correct"]) for record in scored)
    return {
        "expected_samples": len(expected),
        "unique_records": len(records),
        "selected_records": len(selected),
        "statuses": dict(sorted(statuses.items())),
        "ok": len(ok),
        "parsed_predictions": len(parsed),
        "unparsed_predictions": len(ok) - len(parsed),
        "scored": len(scored),
        "correct": correct,
        "accuracy_denominator": len(expected),
        "accuracy": correct / len(expected) if expected else None,
        "parsed_accuracy": correct / len(scored) if scored else None,
        "missing_positions": sorted(expected - set(records)),
        "unexpected_positions": sorted(set(records) - expected),
        "elapsed_seconds_sum": sum(
            float(record.get("elapsed_seconds", 0)) for record in ok
        ),
        "categories": categories,
    }
