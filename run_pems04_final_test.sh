#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_pems04_final_test.sh I_CONFIRM_FINAL_TEST <GPU_ID>
# This deliberately requires a confirmation phrase because it opens the sealed
# PEMS04 test partition for the frozen final protocol.

CONFIRMATION="${1:-}"
GPU_ID="${2:-0}"
EXPECTED_CONFIRMATION="I_CONFIRM_FINAL_TEST"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_PATH="${CONTAINER_PATH:-${HOME}/singularity-containers/tensorflow_23.10.sif}"
EXPERIMENT_ID="pems04_final_test_early_stopping_e150_seeds5"
LOG_PATH="logs/${EXPERIMENT_ID}_$(date +%F_%H-%M).txt"

if [[ "${CONFIRMATION}" != "${EXPECTED_CONFIRMATION}" ]]; then
  echo "Final test remains sealed." >&2
  echo "Usage: $0 ${EXPECTED_CONFIRMATION} <GPU_ID>" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
mkdir -p logs results/pems04_final

for required_file in \
  run_experiments.py \
  run_pems04_smoke.py \
  run_pems04_final_test.py \
  pems04_pipeline.py \
  run_pems04_full.sh \
  results/pems04_full/pems04_full_early_stopping_e150_seeds5.csv \
  results/pems04_full/pems04_full_early_stopping_e150_seeds5.manifest.json \
  data/PEMS04/PEMS04.npz \
  data/PEMS04/PEMS04.csv; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required frozen-protocol file not found: ${PROJECT_DIR}/${required_file}" >&2
    exit 1
  fi
done

if [[ ! -f "${CONTAINER_PATH}" ]]; then
  echo "Singularity image not found: ${CONTAINER_PATH}" >&2
  exit 1
fi

export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${GPU_ID}"
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH="true"
export SINGULARITYENV_CONFIRM_FINAL_TEST="${EXPECTED_CONFIRMATION}"

echo "FINAL TEST AUTHORIZED"
echo "Project: ${PROJECT_DIR}"
echo "Container: ${CONTAINER_PATH}"
echo "Host GPU: ${GPU_ID}"
echo "Output: results/pems04_final/${EXPERIMENT_ID}.csv"
echo "Log: ${LOG_PATH}"

singularity exec --nv "${CONTAINER_PATH}" \
  python3 run_pems04_final_test.py 2>&1 | tee "${LOG_PATH}"
