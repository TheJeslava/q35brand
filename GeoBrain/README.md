# GeoBrain XLRS Pipeline

This directory contains an independent three-phase XLRS pipeline:

1. `stage0`: Qwen3.5-9B receives `prefix1.txt`, the question, and all answer options as text only. Its JSON output is validated and stored field by field. Invalid JSON, schema violations, and non-degenerate fabricated BX coordinates are retried without images; every attempt is retained. A degenerate BX is retained in the Stage 0 record but treated as absent by all later phases.
2. `evidence`: `BX`, `YP`, and `TH` operations generate local visual evidence with the requested crop, expansion, resize, localization, and annotation rules. `WR` is recorded as skipped.
3. `final`: Qwen3.5-9B receives the question, options, one global thumbnail, ordered local evidence, `CO`, and the official XLRS category-specific answer instruction. The answer is parsed and scored with the same protocol as the q35base 650+2430 experiment.

## Default resources

```text
Qwen3.5-9B:  /root/autodl-tmp/checkpoints/Qwen3.5-9B
SAM3:         /root/autodl-tmp/checkpoints/SAM3/sam3.pt
XLRS:         /root/autodl-tmp/data/XLRS-Bench-lite-3080
Stage 0 text: /root/autodl-tmp/GeoBrain/prefix1.txt
Final spec:   /root/autodl-tmp/describeprompt1.md
```

The default `balanced` selection is 5 evenly spaced samples from each of the 13 XLRS categories, for 65 samples total. `--selection 650` reproduces the canonical rule in `650抽取方法`; `--selection remaining` selects its exact 2,430-row complement.

## Run

Run all phases and write results under `GeoBrain/runs/geobrain-xlrs-65`:

```bash
cd /root/autodl-tmp
python GeoBrain/run_pipeline.py --phase all --resume
```

Run the canonical 650 rows, followed by the remaining 2,430 rows:

```bash
python GeoBrain/run_pipeline.py --selection 650 \
  --run-dir GeoBrain/runs/geobrain-xlrs-650 --phase all --resume

python GeoBrain/run_pipeline.py --selection remaining \
  --run-dir GeoBrain/runs/geobrain-xlrs-remaining-2430 --phase all --resume
```

Run one dataset position as a smoke test:

```bash
python GeoBrain/run_pipeline.py \
  --phase all \
  --positions 0 \
  --run-dir GeoBrain/runs/smoke-position-0 \
  --resume
```

Phases can also be run separately with the same selection and run directory:

```bash
python GeoBrain/run_pipeline.py --phase stage0 --resume
python GeoBrain/run_pipeline.py --phase evidence --resume
python GeoBrain/run_pipeline.py --phase final --resume
python GeoBrain/run_pipeline.py --phase score --resume
```

Use `--prefix PATH` to replace the Stage 0 prefix. `--st0up PATH` is accepted as a compatibility alias.

## Outputs

Each run directory contains:

```text
manifest.json       immutable selection and configuration record
stage0.jsonl        complete Stage 0 prompts, raw outputs, parsed fields, and diagnostics
evidence.jsonl      operation records, SAM3 calls, boxes, transforms, and image artifacts
final.jsonl         final multimodal content manifests, raw outputs, predictions, and scores
metrics.json        coverage, parsing, accuracy, and per-category metrics
evidence/           global thumbnails, crops, and TH annotated images
```

JSONL resume semantics use the latest record for each dataset position. A completed `status: ok` position is skipped when `--resume` is supplied.
For a targeted Stage 0 recomputation, use `--phase stage0 --resume --redo-stage0-positions 10,20`; the new records are appended and become the latest records for those positions.
For a targeted evidence recomputation, use `--phase evidence --resume --redo-evidence-positions 10,20`; the new records are appended and become the latest records for those positions.

## Test

```bash
cd /root/autodl-tmp
python -m unittest discover -s GeoBrain -p 'test_*.py' -v
python -m py_compile GeoBrain/pipeline_core.py GeoBrain/run_pipeline.py
```
