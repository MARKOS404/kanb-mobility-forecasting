# KANB tuning workflow

The tuning runner is controlled through environment variables. Use one output CSV per
configuration. Different cluster jobs must never write to the same CSV concurrently.

## Development scope

Tuning uses KANB21, seeds 0/1/2, validation metrics, and the five development series by
default. The test split is not evaluated.

PowerShell example for one learning-rate configuration:

```powershell
$env:EXPERIMENT_ID="lr_1e-4"
$env:OUT_CSV="results/tuning/lr/lr_1e-4.csv"
$env:ACTIVATIONS="kanb21"
$env:SEEDS="0,1,2"
$env:LR="1e-4"
$env:ADAM_EPSILON="1e-7"
$env:BATCH="512"
$env:EPOCHS="150"
$env:RUN_SCOPE="dev"
$env:EVALUATE_TEST="0"
$env:USE_EARLY_STOPPING="0"
python run_experiments.py
```

Bash/cluster equivalent:

```bash
EXPERIMENT_ID=lr_1e-4 \
OUT_CSV=results/tuning/lr/lr_1e-4.csv \
ACTIVATIONS=kanb21 \
SEEDS=0,1,2 \
LR=1e-4 \
ADAM_EPSILON=1e-7 \
BATCH=512 \
EPOCHS=150 \
RUN_SCOPE=dev \
EVALUATE_TEST=0 \
USE_EARLY_STOPPING=0 \
python run_experiments.py
```

Submit one independent job for each candidate value. For the learning-rate stage, use
four different `EXPERIMENT_ID`/`OUT_CSV` pairs for `1e-4`, `3e-4`, `1e-3`, and `3e-3`.

Rank a completed stage with:

```powershell
python summarize_tuning.py results/tuning/lr
```

Lower `score_mean` is better. The score is the validation model MAE divided by the
validation persistence MAE, averaged first across seeds within each series and then
equally across series.

To confirm a top configuration with two more seeds, rerun the same configuration and
the same output file with `SEEDS=0,1,2,3,4`. Resume logic skips seeds 0/1/2 and adds only
3/4. It also refuses to resume if any other configuration value changed.

## Early stopping stage

```powershell
$env:USE_EARLY_STOPPING="1"
$env:EPOCHS="300"
$env:PATIENCE="20"
$env:MIN_DELTA="1e-4"
```

`EPOCHS` is the maximum. `restore_best_weights=True` is applied automatically.

## Learning-rate scheduling and parameter tracking

Use `LR_SCHEDULE=reduce_on_plateau` to reduce Adam's learning rate when validation
loss stops improving. The supported controls are `LR_SCHEDULE_FACTOR`,
`LR_SCHEDULE_PATIENCE`, `LR_SCHEDULE_MIN_LR`, and `LR_SCHEDULE_MIN_DELTA`.
`LR_SCHEDULE=none` keeps the learning rate constant.

For the final exploratory check, `LR_SCHEDULE=reduce_on_plateau_warm_restart`
uses the same plateau reductions and performs one pre-specified reset when the LR
reaches `LR_RESTART_THRESHOLD`. Configure the reset with `LR_RESTART_VALUE` and
`LR_RESTART_MAX`. Each result row records whether and when a restart occurred.
The complete batch-512 and warm-restart comparison is in
`run_final_training_checks.sh`.

Set `PARAM_LOG_INTERVAL=30` to save every activation layer's trainable parameters,
training/validation loss, and current learning rate at epochs 0, 30, 60, 90, 120,
and 150. `PARAM_HISTORY_DIR` controls the output directory. Each run writes a
separate CSV, so concurrent runs do not overwrite one another.

The complete KANB17 follow-up sweep is defined in `run_kanb17_followups.sh`. It
compares depths 2/3/4 with constant learning rate and ReduceLROnPlateau, using five
seeds and validation data only. After it finishes, run
`python3 analyze_kanb17_followups.py` to create the aggregate CSV summaries and,
when matplotlib is installed, the plots.

## Final evaluation

After all hyperparameters are fixed, use a new experiment/output file and enable the
test split exactly once:

```powershell
$env:EXPERIMENT_ID="final_protocol"
$env:OUT_CSV="results/final_protocol.csv"
$env:ACTIVATIONS="kanb17,kanb18,kanb21,relu,gelu,parametricgelu"
$env:SEEDS="0,1,2,3,4"
$env:RUN_SCOPE="all"
$env:EVALUATE_TEST="1"
python run_experiments.py
python analyze_results.py results/final_protocol.csv
```

Set all selected LR, epsilon, batch, epoch/early-stopping, initialization, depth, and
head values in the environment before launching this final run.
