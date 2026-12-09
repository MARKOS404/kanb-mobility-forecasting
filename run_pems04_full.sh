#!/usr/bin/env bash
set -euo pipefail

# Full validation-only PEMS04 activation comparison on the DGX Singularity
# image. The first argument selects the host GPU identifier (default: 0).

GPU_ID="${1:-0}"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_PATH="${CONTAINER_PATH:-${HOME}/singularity-containers/tensorflow_23.10.sif}"
EXPERIMENT_ID="pems04_full_early_stopping_e150_seeds5"
OUTPUT_CSV="results/pems04_full/${EXPERIMENT_ID}.csv"
LOG_PATH="logs/${EXPERIMENT_ID}_$(date +%F_%H-%M).txt"

cd "${PROJECT_DIR}"
mkdir -p logs results/pems04_full

if [[ ! -f "${CONTAINER_PATH}" ]]; then
  echo "Singularity image not found: ${CONTAINER_PATH}" >&2
  exit 1
fi

for required_file in \
  run_experiments.py \
  run_pems04_smoke.py \
  pems04_pipeline.py \
  data/PEMS04/PEMS04.npz \
  data/PEMS04/PEMS04.csv; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required file not found: ${PROJECT_DIR}/${required_file}" >&2
    exit 1
  fi
done

# SINGULARITYENV_ guarantees that these values are available under their
# unprefixed names inside the container.
export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${GPU_ID}"
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH="true"
export SINGULARITYENV_EXPERIMENT_ID="${EXPERIMENT_ID}"
export SINGULARITYENV_PEMS04_SENSORS="202,289,303,2,106"
export SINGULARITYENV_ACTIVATIONS="kanb17,kanb18,kanb21,relu,gelu,parametricgelu"
export SINGULARITYENV_SEEDS="0,1,2,3,4"
export SINGULARITYENV_EPOCHS="150"
export SINGULARITYENV_BATCH="512"
export SINGULARITYENV_LR="3e-4"
export SINGULARITYENV_ADAM_EPSILON="1e-5"
export SINGULARITYENV_TARGET_SCALING="train_per_horizon_standard"
export SINGULARITYENV_USE_EARLY_STOPPING="1"
export SINGULARITYENV_PATIENCE="20"
export SINGULARITYENV_MIN_DELTA="1e-4"
export SINGULARITYENV_OUT_CSV="${OUTPUT_CSV}"

echo "Project: ${PROJECT_DIR}"
echo "Container: ${CONTAINER_PATH}"
echo "Host GPU: ${GPU_ID}"
echo "Output: ${OUTPUT_CSV}"
echo "Log: ${LOG_PATH}"
echo "Test evaluation: disabled"

singularity exec --nv "${CONTAINER_PATH}" \
  python3 run_pems04_smoke.py 2>&1 | tee "${LOG_PATH}"
