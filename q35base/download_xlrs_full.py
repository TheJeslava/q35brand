#!/usr/bin/env python3
"""Download and verify the pinned full XLRS-Bench-lite dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_TARGET = ROOT / "data" / "XLRS-Bench-lite-3080"
DEFAULT_MANIFEST = HERE / "downloads" / "xlrs-full.manifest.json"
REPOSITORY = "initiacms/XLRS-Bench-lite"
REVISION = "e540ee2aa745ce9a83784ae76541ddb7f79f03ac"
ENDPOINT = "https://hf-mirror.com"
EXPECTED_ROWS = 3080
EXPECTED_ARROW_SHARDS = 74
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=30)
    parser.add_argument("--retry-delay", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_workers <= 0:
        raise ValueError("max_workers must be positive")
    if args.max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    if args.retry_delay < 0:
        raise ValueError("retry_delay must be non-negative")

    # Keep transient metadata in q35base and download HTTP ranges directly to
    # the local dataset directory, avoiding a second 38 GB Xet cache copy.
    os.environ.setdefault("HF_HOME", str(HERE / ".hf-cache"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from datasets import DatasetDict, load_from_disk
    from huggingface_hub import snapshot_download

    args.target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.max_attempts + 1):
        try:
            downloaded = snapshot_download(
                repo_id=REPOSITORY,
                repo_type="dataset",
                revision=REVISION,
                endpoint=ENDPOINT,
                local_dir=args.target,
                max_workers=args.max_workers,
            )
            break
        except Exception as exc:
            if attempt == args.max_attempts:
                raise
            delay = min(args.retry_delay * attempt, 60.0)
            print(
                f"download attempt {attempt}/{args.max_attempts} failed: "
                f"{type(exc).__name__}: {exc}; retrying in {delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    if Path(downloaded).resolve() != args.target.resolve():
        raise RuntimeError(f"unexpected download location: {downloaded}")

    arrow_files = sorted((args.target / "train").glob("data-*-of-*.arrow"))
    if len(arrow_files) != EXPECTED_ARROW_SHARDS:
        raise RuntimeError(
            f"expected {EXPECTED_ARROW_SHARDS} Arrow shards, got {len(arrow_files)}"
        )
    loaded = load_from_disk(str(args.target), keep_in_memory=False)
    if not isinstance(loaded, DatasetDict) or "train" not in loaded:
        raise TypeError("download did not produce a DatasetDict with a train split")
    dataset = loaded["train"]
    counts = Counter(str(value) for value in dataset["category"])
    if len(dataset) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} rows, got {len(dataset)}")
    if counts != Counter(EXPECTED_CATEGORY_COUNTS):
        raise RuntimeError(
            f"category counts differ: expected={EXPECTED_CATEGORY_COUNTS}, got={dict(counts)}"
        )

    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "endpoint": ENDPOINT,
        "dataset_path": str(args.target.resolve()),
        "rows": len(dataset),
        "arrow_shards": len(arrow_files),
        "arrow_bytes": sum(path.stat().st_size for path in arrow_files),
        "category_counts": dict(sorted(counts.items())),
        "verified": True,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
