#!/usr/bin/env bash
set -euo pipefail

# KANB17 follow-up requested after the final comparison:
#   depths 2/3/4 x constant LR/ReduceLROnPlateau
#   5 development series x 5 seeds = 25 runs per configuration, 150 total
#   validation-only selection; the test split remains disabled

mkdir -p results/followup/kanb17/param_history logs

for depth in 2 3 4; do
  for schedule in none reduce_on_plateau; do
    if [[ "${schedule}" == "none" ]]; then
      schedule_tag="constant_lr"
    else
      schedule_tag="plateau_lr"
    fi

    experiment_id="kanb17_depth${depth}_${schedule_tag}"
    output_csv="results/followup/kanb17/${experiment_id}.csv"

    echo
    echo "========================================"
    echo "Starting ${experiment_id}"
    echo "Output: ${output_csv}"
    echo "========================================"

    EXPERIMENT_ID="${experiment_id}" \
    OUT_CSV="${output_csv}" \
    ACTIVATIONS="kanb17" \
    SEEDS="0,1,2,3,4" \
    EPOCHS="150" \
    BATCH="256" \
    LR="3e-4" \
    ADAM_EPSILON="1e-5" \
    N_LAYERS="${depth}" \
    N_HEADS="4" \
    USE_EARLY_STOPPING="0" \
    LR_SCHEDULE="${schedule}" \
    LR_SCHEDULE_FACTOR="0.5" \
    LR_SCHEDULE_PATIENCE="10" \
    LR_SCHEDULE_MIN_LR="1e-6" \
    LR_SCHEDULE_MIN_DELTA="1e-4" \
    PARAM_LOG_INTERVAL="30" \
    PARAM_HISTORY_DIR="results/followup/kanb17/param_history" \
    RUN_SCOPE="dev" \
    EVALUATE_TEST="0" \
    python3 run_experiments.py
  done
done

echo
echo "All KANB17 follow-up runs completed."
echo "Result CSVs: results/followup/kanb17/"
echo "Parameter histories: results/followup/kanb17/param_history/"
