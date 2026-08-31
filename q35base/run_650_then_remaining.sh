#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data_path="${XLRS_DATA_PATH:-/root/autodl-tmp/data/XLRS-Bench-lite-3080}"
model_path="${QWEN35_MODEL_PATH:-/root/autodl-tmp/checkpoints/Qwen3.5-9B}"
run_dir="${XLRS_RUN_DIR:-${here}/runs}"

mkdir -p "${run_dir}"

run_phase() {
  local selection="$1"
  local name="$2"
  local result="${run_dir}/${name}.jsonl"
  local selection_manifest="${run_dir}/${name}.selection.json"
  local metrics="${run_dir}/${name}.metrics.json"

  python "${here}/run_xlrs_qwen35.py" \
    --data-path "${data_path}" \
    --model-path "${model_path}" \
    --selection "${selection}" \
    --context-length 16384 \
    --image-size 1024 \
    --output "${result}" \
    --selection-manifest "${selection_manifest}" \
    --resume

  python "${here}/summarize_xlrs_results.py" \
    --input "${result}" \
    --selection-manifest "${selection_manifest}" \
    --output "${metrics}"
}

run_phase 650 "xlrs-qwen35-full-650"
run_phase remaining "xlrs-qwen35-full-remaining-2430"
