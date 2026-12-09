#!/usr/bin/env bash
set -euo pipefail

# Validation-only screening of training settings for KANB17, KANB18, and KANB21.
# Usage: ./run_pems04_kanb_tuning.sh <GPU_ID>

GPU_ID="${1:-0}"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_PATH="${CONTAINER_PATH:-${HOME}/singularity-containers/tensorflow_23.10.sif}"
EXPERIMENT_ID="pems04_kanb_training_sweep_validation_only"
OUTPUT_CSV="results/pems04_tuning/${EXPERIMENT_ID}.csv"
LOG_PATH="logs/${EXPERIMENT_ID}_$(date +%F_%H-%M).txt"

cd "${PROJECT_DIR}"
mkdir -p logs results/pems04_tuning

if [[ ! -f "${CONTAINER_PATH}" ]]; then
  echo "Singularity image not found: ${CONTAINER_PATH}" >&2
  exit 1
fi

for required_file in \
  run_experiments.py \
  run_pems04_kanb_tuning.py \
  pems04_pipeline.py \
  data/PEMS04/PEMS04.npz \
  data/PEMS04/PEMS04.csv; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required file not found: ${PROJECT_DIR}/${required_file}" >&2
    exit 1
  fi
done

export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${GPU_ID}"
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH="true"
export SINGULARITYENV_EXPERIMENT_ID="${EXPERIMENT_ID}"
export SINGULARITYENV_PEMS04_SENSORS="202,289,303,2,106"
export SINGULARITYENV_ACTIVATIONS="kanb17,kanb18,kanb21"
export SINGULARITYENV_SEEDS="0,1,2"
export SINGULARITYENV_KANB_TUNING_PROTOCOLS="control_b512_lr3e4,b256_lr3e4_plateau,b256_lr6e4_plateau,b256_lr1e3_plateau,b128_lr3e4_plateau"
export SINGULARITYENV_EPOCHS="180"
export SINGULARITYENV_ADAM_EPSILON="1e-5"
export SINGULARITYENV_PATIENCE="30"
export SINGULARITYENV_MIN_DELTA="1e-4"
export SINGULARITYENV_LR_FACTOR="0.5"
export SINGULARITYENV_LR_PATIENCE="8"
export SINGULARITYENV_LR_MIN="1e-5"
export SINGULARITYENV_LR_MIN_DELTA="1e-4"
export SINGULARITYENV_OUT_CSV="${OUTPUT_CSV}"

echo "Project: ${PROJECT_DIR}"
echo "Container: ${CONTAINER_PATH}"
echo "Host GPU: ${GPU_ID}"
echo "Output: ${OUTPUT_CSV}"
echo "Log: ${LOG_PATH}"
echo "Runs: 5 protocols x 5 sensors x 3 KANBs x 3 seeds = 225"
echo "Test evaluation: disabled"

singularity exec --nv "${CONTAINER_PATH}" \
  python3 run_pems04_kanb_tuning.py 2>&1 | tee "${LOG_PATH}"
