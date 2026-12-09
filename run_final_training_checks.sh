#!/usr/bin/env bash
set -euo pipefail

# Two final, validation-only checks requested after the KANB17 follow-up:
#   1. Batch 512 versus the existing depth-2/batch-256 constant-LR baseline.
#   2. One LR warm restart after ReduceLROnPlateau lowers LR to <= 1e-5.
# All other choices remain fixed. Test data are not evaluated.

mkdir -p results/followup/final_training/param_history logs

echo
echo "========================================"
echo "Starting KANB17 batch-512 confirmation"
echo "========================================"

EXPERIMENT_ID="kanb17_depth2_batch512_constant_lr" \
OUT_CSV="results/followup/final_training/kanb17_depth2_batch512_constant_lr.csv" \
ACTIVATIONS="kanb17" \
SEEDS="0,1,2,3,4" \
EPOCHS="150" \
BATCH="512" \
LR="3e-4" \
ADAM_EPSILON="1e-5" \
N_LAYERS="2" \
N_HEADS="4" \
USE_EARLY_STOPPING="0" \
LR_SCHEDULE="none" \
PARAM_LOG_INTERVAL="30" \
PARAM_HISTORY_DIR="results/followup/final_training/param_history" \
RUN_SCOPE="dev" \
EVALUATE_TEST="0" \
python3 run_experiments.py

echo
echo "========================================"
echo "Starting KANB17 one-warm-restart check"
echo "========================================"

EXPERIMENT_ID="kanb17_depth2_plateau_warm_restart" \
OUT_CSV="results/followup/final_training/kanb17_depth2_plateau_warm_restart.csv" \
ACTIVATIONS="kanb17" \
SEEDS="0,1,2,3,4" \
EPOCHS="150" \
BATCH="256" \
LR="3e-4" \
ADAM_EPSILON="1e-5" \
N_LAYERS="2" \
N_HEADS="4" \
USE_EARLY_STOPPING="0" \
LR_SCHEDULE="reduce_on_plateau_warm_restart" \
LR_SCHEDULE_FACTOR="0.5" \
LR_SCHEDULE_PATIENCE="10" \
LR_SCHEDULE_MIN_LR="1e-6" \
LR_SCHEDULE_MIN_DELTA="1e-4" \
LR_RESTART_THRESHOLD="1e-5" \
LR_RESTART_VALUE="3e-4" \
LR_RESTART_MAX="1" \
PARAM_LOG_INTERVAL="1" \
PARAM_HISTORY_DIR="results/followup/final_training/param_history" \
RUN_SCOPE="dev" \
EVALUATE_TEST="0" \
python3 run_experiments.py

echo
echo "Final training checks completed."
echo "Results: results/followup/final_training/"
echo "Parameter histories: results/followup/final_training/param_history/"

python3 analyze_final_training_checks.py
