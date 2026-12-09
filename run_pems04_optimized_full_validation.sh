#!/usr/bin/env bash
set -euo pipefail

# Full six-activation, five-seed validation comparison under the shared protocol
# selected by the completed KANB-only sweep. Usage: $0 <GPU_ID>

GPU_ID="${1:-0}"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_PATH="${CONTAINER_PATH:-${HOME}/singularity-containers/tensorflow_23.10.sif}"
EXPERIMENT_ID="pems04_optimized_shared_b256_lr1e3_plateau_e180_seeds5"
OUTPUT_CSV="results/pems04_optimized_validation/${EXPERIMENT_ID}.csv"
LOG_PATH="logs/${EXPERIMENT_ID}_$(date +%F_%H-%M).txt"

cd "${PROJECT_DIR}"
mkdir -p logs results/pems04_optimized_validation

if [[ ! -f "${CONTAINER_PATH}" ]]; then
  echo "Singularity image not found: ${CONTAINER_PATH}" >&2
  exit 1
fi

for required_file in \
  run_experiments.py \
  run_pems04_optimized_full_validation.py \
  pems04_pipeline.py \
  data/PEMS04/PEMS04.npz \
  data/PEMS04/PEMS04.csv \
  results/pems04_tuning/pems04_kanb_training_sweep_validation_only.csv \
  results/pems04_tuning/pems04_kanb_training_sweep_validation_only.manifest.json \
  results/pems04_tuning/pems04_kanb_training_sweep_validation_only_selection.json; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required frozen-protocol file not found: ${PROJECT_DIR}/${required_file}" >&2
    exit 1
  fi
done

export SINGULARITYENV_CUDA_VISIBLE_DEVICES="${GPU_ID}"
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH="true"
export SINGULARITYENV_EXPERIMENT_ID="${EXPERIMENT_ID}"
export SINGULARITYENV_PEMS04_SENSORS="202,289,303,2,106"
export SINGULARITYENV_ACTIVATIONS="kanb17,kanb18,kanb21,relu,gelu,parametricgelu"
export SINGULARITYENV_SEEDS="0,1,2,3,4"
export SINGULARITYENV_EPOCHS="180"
export SINGULARITYENV_BATCH="256"
export SINGULARITYENV_LR="1e-3"
export SINGULARITYENV_ADAM_EPSILON="1e-5"
export SINGULARITYENV_TARGET_SCALING="train_per_horizon_standard"
export SINGULARITYENV_USE_EARLY_STOPPING="1"
export SINGULARITYENV_PATIENCE="30"
export SINGULARITYENV_MIN_DELTA="1e-4"
export SINGULARITYENV_LR_SCHEDULE="reduce_on_plateau"
export SINGULARITYENV_LR_FACTOR="0.5"
export SINGULARITYENV_LR_PATIENCE="8"
export SINGULARITYENV_LR_MIN="1e-5"
export SINGULARITYENV_LR_MIN_DELTA="1e-4"
export SINGULARITYENV_OUT_CSV="${OUTPUT_CSV}"

echo "Project: ${PROJECT_DIR}"
echo "Container: ${CONTAINER_PATH}"
echo "Host GPU: ${GPU_ID}"
echo "Selected protocol: b256_lr1e3_plateau"
echo "Output: ${OUTPUT_CSV}"
echo "Log: ${LOG_PATH}"
echo "Runs: 5 sensors x 6 activations x 5 seeds = 150"
echo "Test evaluation: disabled"

singularity exec --nv "${CONTAINER_PATH}" \
  python3 run_pems04_optimized_full_validation.py 2>&1 | tee "${LOG_PATH}"
