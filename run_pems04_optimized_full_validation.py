"""Full validation comparison using the KANB-selected PEMS04 protocol.

The shared protocol was selected by the completed KANB-only training sweep.
This runner verifies that evidence, applies exactly the same training settings
to all six activations, and deliberately never evaluates test metrics. Results
are written after every run so the DGX job can be resumed safely.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from pems04_pipeline import SELECTED_SENSORS, build_datasets
from run_experiments import (
    INIT_PARAMS,
    activation_params,
    build_model,
    optimizer_learning_rate,
    persistence_mae,
)


def env_list(name: str, default: str, cast=str) -> list:
    raw = os.getenv(name, default)
    return [cast(value.strip()) for value in raw.split(",") if value.strip()]


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value; found {raw!r}")


EXPERIMENT_ID = os.getenv(
    "EXPERIMENT_ID",
    "pems04_optimized_shared_b256_lr1e3_plateau_e180_seeds5",
)
SENSORS = env_list(
    "PEMS04_SENSORS",
    ",".join(str(sensor) for sensor in SELECTED_SENSORS),
    int,
)
ACTIVATIONS = env_list(
    "ACTIVATIONS",
    "kanb17,kanb18,kanb21,relu,gelu,parametricgelu",
)
SEEDS = env_list("SEEDS", "0,1,2,3,4", int)
EPOCHS = int(os.getenv("EPOCHS", "180"))
BATCH = int(os.getenv("BATCH", "256"))
LR = float(os.getenv("LR", "1e-3"))
ADAM_EPSILON = float(os.getenv("ADAM_EPSILON", "1e-5"))
TARGET_SCALING = os.getenv(
    "TARGET_SCALING", "train_per_horizon_standard"
).strip().lower()
USE_EARLY_STOPPING = env_bool("USE_EARLY_STOPPING", True)
PATIENCE = int(os.getenv("PATIENCE", "30"))
MIN_DELTA = float(os.getenv("MIN_DELTA", "1e-4"))
LR_SCHEDULE = os.getenv("LR_SCHEDULE", "reduce_on_plateau").strip().lower()
LR_FACTOR = float(os.getenv("LR_FACTOR", "0.5"))
LR_PATIENCE = int(os.getenv("LR_PATIENCE", "8"))
LR_MIN = float(os.getenv("LR_MIN", "1e-5"))
LR_MIN_DELTA = float(os.getenv("LR_MIN_DELTA", "1e-4"))
SELECTED_PROTOCOL_ID = "b256_lr1e3_plateau"
TRAINING_PROTOCOL_ID = (
    f"early_stopping={int(USE_EARLY_STOPPING)};"
    f"patience={PATIENCE};min_delta={MIN_DELTA:g};"
    f"restore_best_weights={int(USE_EARLY_STOPPING)};"
    f"lr_schedule={LR_SCHEDULE};lr_factor={LR_FACTOR:g};"
    f"lr_patience={LR_PATIENCE};lr_min={LR_MIN:g};"
    f"lr_min_delta={LR_MIN_DELTA:g}"
)
OUT_CSV = Path(
    os.getenv(
        "OUT_CSV",
        f"results/pems04_optimized_validation/{EXPERIMENT_ID}.csv",
    )
)
TUNING_DIR = Path("results/pems04_tuning")
TUNING_RAW = TUNING_DIR / "pems04_kanb_training_sweep_validation_only.csv"
TUNING_MANIFEST = TUNING_DIR / "pems04_kanb_training_sweep_validation_only.manifest.json"
TUNING_SELECTION = TUNING_DIR / "pems04_kanb_training_sweep_validation_only_selection.json"

if EPOCHS <= 0 or BATCH <= 0:
    raise ValueError("EPOCHS and BATCH must be positive")
if LR <= 0 or ADAM_EPSILON <= 0:
    raise ValueError("LR and ADAM_EPSILON must be positive")
if PATIENCE <= 0 or MIN_DELTA < 0:
    raise ValueError("PATIENCE must be positive and MIN_DELTA non-negative")
if LR_SCHEDULE != "reduce_on_plateau":
    raise ValueError("LR_SCHEDULE is locked to 'reduce_on_plateau'")
if not 0 < LR_FACTOR < 1 or LR_PATIENCE <= 0 or LR_MIN <= 0:
    raise ValueError("Invalid ReduceLROnPlateau configuration")
if LR_MIN_DELTA < 0 or PATIENCE <= LR_PATIENCE:
    raise ValueError("PATIENCE must exceed LR_PATIENCE and deltas must be non-negative")
if TARGET_SCALING not in {"none", "train_per_horizon_standard"}:
    raise ValueError(
        "TARGET_SCALING must be 'none' or 'train_per_horizon_standard'"
    )
if not SENSORS or not ACTIVATIONS or not SEEDS:
    raise ValueError("Sensors, activations, and seeds must not be empty")
if not set(SENSORS).issubset(set(SELECTED_SENSORS)):
    raise ValueError(
        f"Sensors must be drawn from frozen set {SELECTED_SENSORS}"
    )
if TARGET_SCALING != "train_per_horizon_standard":
    raise ValueError("The selected protocol requires train-only per-horizon scaling")
if not USE_EARLY_STOPPING:
    raise ValueError("The selected protocol requires early stopping")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_tuning_evidence() -> dict:
    """Recompute the shared protocol choice without reading any test metric."""
    for path in (TUNING_RAW, TUNING_MANIFEST, TUNING_SELECTION):
        if not path.is_file():
            raise FileNotFoundError(f"Required tuning evidence not found: {path}")

    tuning_manifest = json.loads(TUNING_MANIFEST.read_text(encoding="utf-8"))
    tuning_selection = json.loads(TUNING_SELECTION.read_text(encoding="utf-8"))
    tuning = pd.read_csv(TUNING_RAW)
    if tuning_manifest.get("state") != "complete":
        raise ValueError("The KANB tuning manifest is not complete")
    if tuning_selection.get("state") != "complete":
        raise ValueError("The KANB tuning selection is not complete")
    if bool(tuning_manifest.get("test_metrics_evaluated")):
        raise ValueError("Tuning manifest reports test evaluation")
    if bool(tuning_selection.get("selection_uses_test_metrics")):
        raise ValueError("Tuning selection reports test-based selection")
    if len(tuning) != 225 or not tuning["status"].eq("ok").all():
        raise ValueError("Expected 225 successful KANB tuning runs")
    if tuning["test_metrics_evaluated"].astype(bool).any():
        raise ValueError("Tuning CSV contains a test-evaluated row")
    key_columns = ["protocol_id", "grid_id", "activation", "seed"]
    if tuning.duplicated(key_columns).any():
        raise ValueError("Tuning CSV contains duplicate protocol/run keys")
    expected_protocols = {
        "control_b512_lr3e4",
        "b256_lr3e4_plateau",
        "b256_lr6e4_plateau",
        "b256_lr1e3_plateau",
        "b128_lr3e4_plateau",
    }
    if set(tuning["protocol_id"]) != expected_protocols:
        raise ValueError("Tuning CSV protocol grid is not the frozen five-protocol grid")
    if set(tuning["activation"]) != {"kanb17", "kanb18", "kanb21"}:
        raise ValueError("Tuning CSV does not contain the three expected KANBs")
    if set(tuning["grid_id"].astype(int)) != set(SELECTED_SENSORS):
        raise ValueError("Tuning CSV sensor set differs from the frozen set")
    if set(tuning["seed"].astype(int)) != {0, 1, 2}:
        raise ValueError("Tuning CSV seed set differs from the screening design")

    protocol_means = (
        tuning.groupby("protocol_id")["val_relative_mae"].mean().sort_values()
    )
    if protocol_means.index[0] != SELECTED_PROTOCOL_ID:
        raise ValueError(
            f"Recomputed shared winner is {protocol_means.index[0]}, "
            f"not {SELECTED_PROTOCOL_ID}"
        )
    selected_rows = tuning.loc[tuning["protocol_id"].eq(SELECTED_PROTOCOL_ID)]
    if not selected_rows["batch"].eq(BATCH).all():
        raise ValueError("Selected tuning rows do not match the locked batch")
    if not np.isclose(selected_rows["learning_rate_initial"], LR).all():
        raise ValueError("Selected tuning rows do not match the locked learning rate")
    if not selected_rows["lr_schedule"].eq(LR_SCHEDULE).all():
        raise ValueError("Selected tuning rows do not match the locked LR schedule")

    return {
        "selected_protocol_id": SELECTED_PROTOCOL_ID,
        "selection_target": "mean validation relative MAE across all three KANBs",
        "selected_mean_val_relative_mae": float(protocol_means.iloc[0]),
        "control_mean_val_relative_mae": float(
            protocol_means.loc["control_b512_lr3e4"]
        ),
        "improvement_vs_control_pct": float(
            100.0
            * (
                protocol_means.loc["control_b512_lr3e4"]
                - protocol_means.iloc[0]
            )
            / protocol_means.loc["control_b512_lr3e4"]
        ),
        "tuning_raw_sha256": sha256(TUNING_RAW),
        "tuning_manifest_sha256": sha256(TUNING_MANIFEST),
        "tuning_selection_sha256": sha256(TUNING_SELECTION),
        "protocol_means": {
            str(key): float(value) for key, value in protocol_means.items()
        },
    }


def write_manifest(
    tuning_evidence: dict,
    state: str,
    completed_runs: int,
    expected_runs: int,
) -> None:
    raw_dir = Path("data/PEMS04")
    files = {
        "PEMS04.npz": sha256(raw_dir / "PEMS04.npz"),
        "PEMS04.csv": sha256(raw_dir / "PEMS04.csv"),
        "pems04_pipeline.py": sha256("pems04_pipeline.py"),
        "run_pems04_optimized_full_validation.py": sha256(__file__),
        "run_experiments.py": sha256("run_experiments.py"),
        str(TUNING_RAW): sha256(TUNING_RAW),
        str(TUNING_MANIFEST): sha256(TUNING_MANIFEST),
        str(TUNING_SELECTION): sha256(TUNING_SELECTION),
    }
    full_launch_script = Path("run_pems04_optimized_full_validation.sh")
    if full_launch_script.exists():
        files[full_launch_script.name] = sha256(full_launch_script)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "full validation-only comparison under KANB-selected shared protocol",
        "state": state,
        "test_metrics_evaluated": False,
        "completed_runs": completed_runs,
        "expected_runs": expected_runs,
        "selection_evidence": tuning_evidence,
        "sensors": SENSORS,
        "frozen_sensor_set": list(SELECTED_SENSORS),
        "activations": ACTIVATIONS,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "optimizer": {
            "name": "Adam",
            "learning_rate": LR,
            "epsilon": ADAM_EPSILON,
        },
        "target_scaling": TARGET_SCALING,
        "training_control": {
            "protocol_id": TRAINING_PROTOCOL_ID,
            "selected_protocol_id": SELECTED_PROTOCOL_ID,
            "use_early_stopping": USE_EARLY_STOPPING,
            "monitor": "val_loss",
            "mode": "min",
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "restore_best_weights": USE_EARLY_STOPPING,
            "maximum_epochs": EPOCHS,
            "learning_rate_schedule": {
                "name": LR_SCHEDULE,
                "factor": LR_FACTOR,
                "patience": LR_PATIENCE,
                "min_lr": LR_MIN,
                "min_delta": LR_MIN_DELTA,
            },
        },
        "model": {
            "d_model": 64,
            "layers": 2,
            "heads": 4,
            "ff_dim": 128,
            "dropout": 0.1,
        },
        "initial_activation_parameters": INIT_PARAMS,
        "files": files,
    }
    manifest_path = OUT_CSV.with_suffix(".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary_path, manifest_path)


def write_results_atomically(results: list[dict]) -> None:
    """Preserve the previous CSV if a low-disk write cannot complete."""
    temporary_path = OUT_CSV.with_suffix(OUT_CSV.suffix + ".tmp")
    pd.DataFrame(results).to_csv(temporary_path, index=False)
    os.replace(temporary_path, OUT_CSV)


class GuaranteedBestEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """Early stopping that also restores the best weights at max epochs.

    Keras 2.15 restores best weights when patience triggers. This final hook
    additionally guarantees restoration when training reaches the configured
    maximum epoch before the patience condition fires.
    """

    def on_train_end(self, logs=None) -> None:
        super().on_train_end(logs)
        if self.restore_best_weights and self.best_weights is not None:
            self.model.set_weights(self.best_weights)


class LearningRateTrace(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def on_epoch_end(self, epoch, logs=None) -> None:
        self.values.append(optimizer_learning_rate(self.model.optimizer))


def get_train_validation_arrays(
    prepared: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Materialize train/validation only and return an auditable test count."""
    all_horizons_valid = prepared["valid"].all(axis=1)
    arrays = []
    for split in ("train", "val"):
        mask = prepared["split"].eq(split) & all_horizons_valid
        arrays.extend(
            [
                prepared["X"].loc[mask].to_numpy("float32"),
                prepared["Y"].loc[mask].to_numpy("float32"),
            ]
        )
    test_mask = prepared["split"].eq("test") & all_horizons_valid
    return (*arrays, int(test_mask.sum()))


def run_train_scaled_once(
    datasets: dict,
    sensor_id: int,
    activation: str,
    seed: int,
) -> dict:
    """Train on targets standardized with training rows, evaluate in raw units."""
    prepared = datasets[("PEMS04", sensor_id)]
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        n_test,
    ) = get_train_validation_arrays(prepared)

    target_center = y_train.mean(axis=0)
    target_scale = y_train.std(axis=0)
    target_scale = np.where(target_scale > 1e-6, target_scale, 1.0)
    y_train_scaled = (y_train - target_center) / target_scale
    y_validation_scaled = (y_validation - target_center) / target_scale

    tf.keras.utils.set_random_seed(seed)
    model, activation_layers = build_model(X_train.shape[1], activation)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LR,
            epsilon=ADAM_EPSILON,
        ),
        loss="mae",
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_lr=LR_MIN,
        min_delta=LR_MIN_DELTA,
        verbose=0,
    )
    early_stopping = GuaranteedBestEarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        restore_best_weights=True,
        verbose=0,
    )
    lr_trace = LearningRateTrace()
    callbacks: list[tf.keras.callbacks.Callback] = [
        reduce_lr,
        early_stopping,
        lr_trace,
    ]
    start = time.time()
    history = model.fit(
        X_train,
        y_train_scaled,
        validation_data=(X_validation, y_validation_scaled),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=callbacks,
        verbose=0,
    )
    train_time = time.time() - start

    epochs_ran = len(history.history["loss"])
    raw_best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    weights_restored = bool(early_stopping.best_weights is not None)
    if not weights_restored:
        raise RuntimeError("Early stopping did not retain validation-selected weights")
    selected_epoch = int(
        getattr(early_stopping, "best_epoch", raw_best_epoch - 1) + 1
    )
    selected_validation_loss = float(
        model.evaluate(X_validation, y_validation_scaled, verbose=0)
    )

    validation_prediction_scaled = model.predict(X_validation, verbose=0)
    validation_prediction = np.maximum(
        0.0,
        validation_prediction_scaled * target_scale + target_center,
    )
    validation_mae = np.abs(y_validation - validation_prediction).mean(axis=0)
    validation_persistence = persistence_mae(prepared, "val")
    persistence_mean = float(validation_persistence.mean())
    relative_mae = float(validation_mae.mean() / persistence_mean)

    record = {
        "region": "PEMS04",
        "grid_id": sensor_id,
        "activation": activation,
        "seed": seed,
        "epochs": EPOCHS,
        "epochs_requested": EPOCHS,
        "epochs_ran": epochs_ran,
        "batch": BATCH,
        "learning_rate": LR,
        "learning_rate_initial": LR,
        "learning_rate_final": float(lr_trace.values[-1]),
        "lr_schedule": LR_SCHEDULE,
        "lr_schedule_factor": LR_FACTOR,
        "lr_schedule_patience": LR_PATIENCE,
        "lr_schedule_min_lr": LR_MIN,
        "lr_schedule_min_delta": LR_MIN_DELTA,
        "lr_reductions": int(
            sum(
                current < previous * (1.0 - 1e-9)
                for previous, current in zip(
                    lr_trace.values, lr_trace.values[1:]
                )
            )
        ),
        "adam_epsilon": ADAM_EPSILON,
        "selected_protocol_id": SELECTED_PROTOCOL_ID,
        "target_scaling": TARGET_SCALING,
        "target_center": json.dumps(target_center.astype(float).tolist()),
        "target_scale": json.dumps(target_scale.astype(float).tolist()),
        "train_time_s": round(train_time, 1),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_validation)),
        "n_test": n_test,
        "evaluate_test": False,
        "training_protocol_id": TRAINING_PROTOCOL_ID,
        "use_early_stopping": USE_EARLY_STOPPING,
        "early_stopping_patience": PATIENCE if USE_EARLY_STOPPING else None,
        "early_stopping_min_delta": MIN_DELTA if USE_EARLY_STOPPING else None,
        "early_stopped": bool(epochs_ran < EPOCHS),
        "weights_restored_from_best_validation_epoch": weights_restored,
        "selected_weights_epoch": selected_epoch,
        "val_loss_scaled_selected_weights": selected_validation_loss,
        "val_loss_scaled_final": float(history.history["val_loss"][-1]),
        "val_loss_scaled_best": float(np.min(history.history["val_loss"])),
        "val_loss_scaled_best_epoch": raw_best_epoch,
        "final_params": json.dumps(
            [activation_params(layer) for layer in activation_layers],
            sort_keys=True,
        ),
        "val_relative_mae": relative_mae,
        "val_skill_persistence": float(1.0 - relative_mae),
    }
    for horizon_index in range(6):
        record[f"val_mae_t{horizon_index + 1}_model"] = float(
            validation_mae[horizon_index]
        )
        record[f"val_mae_t{horizon_index + 1}_pers"] = float(
            validation_persistence[horizon_index]
        )
    return record


def validate_resume(frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    required = {
        "experiment_id",
        "grid_id",
        "activation",
        "seed",
        "status",
        "test_metrics_evaluated",
        "training_protocol_id",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Cannot resume CSV; missing columns: {missing}")
    if not frame["experiment_id"].astype(str).eq(EXPERIMENT_ID).all():
        raise ValueError("Cannot resume CSV from a different experiment")
    if frame["test_metrics_evaluated"].astype(str).str.lower().isin({"true", "1"}).any():
        raise ValueError("Refusing to resume a file containing test evaluation")
    ok = frame.loc[frame["status"].eq("ok")]
    if not ok.empty:
        expected = {
            "epochs_requested": EPOCHS,
            "batch": BATCH,
            "learning_rate_initial": LR,
            "lr_schedule": LR_SCHEDULE,
            "selected_protocol_id": SELECTED_PROTOCOL_ID,
            "training_protocol_id": TRAINING_PROTOCOL_ID,
            "target_scaling": TARGET_SCALING,
        }
        for column, wanted in expected.items():
            if column not in ok.columns:
                raise ValueError(f"Cannot resume CSV; missing config column {column}")
            observed = ok[column]
            if isinstance(wanted, float):
                compatible = np.isclose(observed.astype(float), wanted).all()
            else:
                compatible = observed.astype(str).eq(str(wanted)).all()
            if not compatible:
                raise ValueError(
                    f"Cannot resume CSV: {column} does not match {wanted!r}"
                )
        if ok.duplicated(["grid_id", "activation", "seed"]).any():
            raise ValueError("Cannot resume CSV containing duplicate successful keys")


def run() -> pd.DataFrame:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    tuning_evidence = verify_tuning_evidence()
    expected_runs = len(SENSORS) * len(ACTIVATIONS) * len(SEEDS)

    if OUT_CSV.exists() and OUT_CSV.stat().st_size > 0:
        existing = pd.read_csv(OUT_CSV)
        validate_resume(existing)
        results = existing.to_dict("records")
    else:
        results = []
    completed = {
        (int(row["grid_id"]), str(row["activation"]), int(row["seed"]))
        for row in results
        if row.get("status") == "ok"
        and int(row.get("epochs_requested", -1)) == EPOCHS
        and str(row.get("training_protocol_id", "")) == TRAINING_PROTOCOL_ID
    }
    write_manifest(
        tuning_evidence,
        state="running",
        completed_runs=len(completed),
        expected_runs=expected_runs,
    )
    datasets = build_datasets(sensors=SENSORS)

    for sensor_id in SENSORS:
        for activation in ACTIVATIONS:
            for seed in SEEDS:
                key = (sensor_id, activation, seed)
                if key in completed:
                    print(f"skip completed {key}", flush=True)
                    continue
                print(
                    f"run sensor={sensor_id} activation={activation} "
                    f"seed={seed} epochs={EPOCHS}",
                    flush=True,
                )
                tf.keras.backend.clear_session()
                gc.collect()
                try:
                    record = run_train_scaled_once(
                        datasets=datasets,
                        sensor_id=sensor_id,
                        activation=activation,
                        seed=seed,
                    )
                    record.update(
                        {
                            "experiment_id": EXPERIMENT_ID,
                            "status": "ok",
                            "purpose": "optimized_full_validation_comparison",
                            "test_metrics_evaluated": False,
                            "target_scaling": TARGET_SCALING,
                            "training_protocol_id": TRAINING_PROTOCOL_ID,
                            "feature_count": datasets[("PEMS04", sensor_id)]["X"].shape[1],
                            "neighbours": json.dumps(
                                datasets[("PEMS04", sensor_id)]["metadata"]["neighbours"]
                            ),
                        }
                    )
                    print(
                        f"  ok {record['train_time_s']}s | "
                        f"val_relative_mae={record['val_relative_mae']:.4f}",
                        flush=True,
                    )
                except Exception as exc:
                    record = {
                        "region": "PEMS04",
                        "grid_id": sensor_id,
                        "activation": activation,
                        "seed": seed,
                        "epochs_requested": EPOCHS,
                        "experiment_id": EXPERIMENT_ID,
                        "status": "FAIL",
                        "purpose": "optimized_full_validation_comparison",
                        "test_metrics_evaluated": False,
                        "target_scaling": TARGET_SCALING,
                        "training_protocol_id": TRAINING_PROTOCOL_ID,
                        "selected_protocol_id": SELECTED_PROTOCOL_ID,
                        "batch": BATCH,
                        "learning_rate_initial": LR,
                        "lr_schedule": LR_SCHEDULE,
                        "error": repr(exc),
                    }
                    print(f"  FAIL {exc!r}", flush=True)
                # TensorFlow can retain enough memory to force Windows to grow
                # its pagefile. Release it before writing on space-constrained
                # machines, then save atomically so old results remain intact.
                tf.keras.backend.clear_session()
                gc.collect()
                results.append(record)
                write_results_atomically(results)

    frame = pd.DataFrame(results)
    ok = frame[frame["status"] == "ok"].copy()
    successful_keys = ok.drop_duplicates(["grid_id", "activation", "seed"])
    final_state = (
        "complete"
        if len(successful_keys) == expected_runs
        else "complete_with_failures"
    )
    write_manifest(
        tuning_evidence,
        state=final_state,
        completed_runs=len(successful_keys),
        expected_runs=expected_runs,
    )
    if not ok.empty:
        summary = (
            ok.groupby("activation", as_index=False)
            .agg(
                sensors=("grid_id", "nunique"),
                mean_val_relative_mae=("val_relative_mae", "mean"),
                mean_val_skill=("val_skill_persistence", "mean"),
                total_train_time_s=("train_time_s", "sum"),
            )
            .sort_values("mean_val_relative_mae")
        )
        print("\nOptimized full validation summary")
        print(summary.to_string(index=False))
    return frame


if __name__ == "__main__":
    print(
        f"{EXPERIMENT_ID}: sensors={SENSORS}, activations={ACTIVATIONS}, "
        f"seeds={SEEDS}, epochs={EPOCHS}, batch={BATCH}, "
        f"target_scaling={TARGET_SCALING}, "
        f"early_stopping={USE_EARLY_STOPPING}, patience={PATIENCE}, "
        f"min_delta={MIN_DELTA:g}, lr_schedule={LR_SCHEDULE}; "
        "test evaluation disabled"
    )
    run()
