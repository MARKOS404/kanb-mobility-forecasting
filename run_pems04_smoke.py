"""Validation-only KANB experiments for the frozen PEMS04 sensor subset.

This runner deliberately never evaluates test metrics.  It reuses the thesis
Transformer and activation implementations from ``run_experiments.py`` and
writes after every run so a long CPU job can be resumed safely.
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
    get_split_arrays,
    persistence_mae,
    run_once,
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


EXPERIMENT_ID = os.getenv("EXPERIMENT_ID", "pems04_validation_smoke")
SENSORS = env_list(
    "PEMS04_SENSORS",
    str(SELECTED_SENSORS[0]),
    int,
)
ACTIVATIONS = env_list(
    "ACTIVATIONS",
    "kanb17,kanb18,kanb21,relu,gelu,parametricgelu",
)
SEEDS = env_list("SEEDS", "0", int)
EPOCHS = int(os.getenv("EPOCHS", "2"))
BATCH = int(os.getenv("BATCH", "512"))
LR = float(os.getenv("LR", "3e-4"))
ADAM_EPSILON = float(os.getenv("ADAM_EPSILON", "1e-5"))
TARGET_SCALING = os.getenv("TARGET_SCALING", "none").strip().lower()
USE_EARLY_STOPPING = env_bool("USE_EARLY_STOPPING", False)
PATIENCE = int(os.getenv("PATIENCE", "20"))
MIN_DELTA = float(os.getenv("MIN_DELTA", "1e-4"))
TRAINING_PROTOCOL_ID = (
    f"early_stopping={int(USE_EARLY_STOPPING)};"
    f"patience={PATIENCE};min_delta={MIN_DELTA:g};"
    f"restore_best_weights={int(USE_EARLY_STOPPING)}"
)
OUT_CSV = Path(
    os.getenv(
        "OUT_CSV",
        f"results/pems04_smoke/{EXPERIMENT_ID}.csv",
    )
)

if EPOCHS <= 0 or BATCH <= 0:
    raise ValueError("EPOCHS and BATCH must be positive")
if LR <= 0 or ADAM_EPSILON <= 0:
    raise ValueError("LR and ADAM_EPSILON must be positive")
if PATIENCE <= 0 or MIN_DELTA < 0:
    raise ValueError("PATIENCE must be positive and MIN_DELTA non-negative")
if TARGET_SCALING not in {"none", "train_per_horizon_standard"}:
    raise ValueError(
        "TARGET_SCALING must be 'none' or 'train_per_horizon_standard'"
    )
if not SENSORS or not ACTIVATIONS or not SEEDS:
    raise ValueError("Sensors, activations, and seeds must not be empty")
if not set(SENSORS).issubset(set(SELECTED_SENSORS)):
    raise ValueError(
        f"Smoke-test sensors must be drawn from frozen set {SELECTED_SENSORS}"
    )


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest() -> None:
    raw_dir = Path("data/PEMS04")
    files = {
        "PEMS04.npz": sha256(raw_dir / "PEMS04.npz"),
        "PEMS04.csv": sha256(raw_dir / "PEMS04.csv"),
        "pems04_pipeline.py": sha256("pems04_pipeline.py"),
        "run_pems04_smoke.py": sha256(__file__),
        "run_experiments.py": sha256("run_experiments.py"),
    }
    full_launch_script = Path("run_pems04_full.sh")
    if full_launch_script.exists():
        files[full_launch_script.name] = sha256(full_launch_script)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "validation-only activation comparison; test set sealed",
        "test_metrics_evaluated": False,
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
            "use_early_stopping": USE_EARLY_STOPPING,
            "monitor": "val_loss",
            "mode": "min",
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "restore_best_weights": USE_EARLY_STOPPING,
            "maximum_epochs": EPOCHS,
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
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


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


def run_train_scaled_once(
    datasets: dict,
    sensor_id: int,
    activation: str,
    seed: int,
) -> dict:
    """Train on targets standardized with training rows, evaluate in raw units."""
    prepared = datasets[("PEMS04", sensor_id)]
    arrays = get_split_arrays(prepared)
    X_train, y_train = arrays["train"]
    X_validation, y_validation = arrays["val"]
    _X_test, y_test = arrays["test"]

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
    callbacks: list[tf.keras.callbacks.Callback] = []
    early_stopping = None
    if USE_EARLY_STOPPING:
        early_stopping = GuaranteedBestEarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            restore_best_weights=True,
            verbose=0,
        )
        callbacks.append(early_stopping)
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
    weights_restored = bool(
        early_stopping is not None and early_stopping.best_weights is not None
    )
    if weights_restored:
        selected_epoch = int(
            getattr(early_stopping, "best_epoch", raw_best_epoch - 1) + 1
        )
    else:
        selected_epoch = epochs_ran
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
        "adam_epsilon": ADAM_EPSILON,
        "target_scaling": TARGET_SCALING,
        "target_center": json.dumps(target_center.astype(float).tolist()),
        "target_scale": json.dumps(target_scale.astype(float).tolist()),
        "train_time_s": round(train_time, 1),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_validation)),
        "n_test": int(len(y_test)),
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


def run() -> pd.DataFrame:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    datasets = build_datasets(sensors=SENSORS)
    write_manifest()

    if OUT_CSV.exists() and OUT_CSV.stat().st_size > 0:
        results = pd.read_csv(OUT_CSV).to_dict("records")
    else:
        results = []
    completed = {
        (int(row["grid_id"]), str(row["activation"]), int(row["seed"]))
        for row in results
        if row.get("status") == "ok"
        and int(row.get("epochs_requested", -1)) == EPOCHS
        and str(row.get("training_protocol_id", "")) == TRAINING_PROTOCOL_ID
    }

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
                    if TARGET_SCALING == "train_per_horizon_standard":
                        record = run_train_scaled_once(
                            datasets=datasets,
                            sensor_id=sensor_id,
                            activation=activation,
                            seed=seed,
                        )
                    else:
                        record = run_once(
                            datasets=datasets,
                            region="PEMS04",
                            grid=sensor_id,
                            activation=activation,
                            seed=seed,
                            epochs=EPOCHS,
                            batch=BATCH,
                            lr=LR,
                            adam_epsilon=ADAM_EPSILON,
                            use_early_stopping=USE_EARLY_STOPPING,
                            evaluate_test=False,
                            verbose=0,
                            experiment_id=EXPERIMENT_ID,
                        )
                    record.update(
                        {
                            "experiment_id": EXPERIMENT_ID,
                            "status": "ok",
                            "purpose": "validation_experiment",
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
                        "purpose": "validation_experiment",
                        "test_metrics_evaluated": False,
                        "target_scaling": TARGET_SCALING,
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
        print("\nValidation-only smoke summary")
        print(summary.to_string(index=False))
    return frame


if __name__ == "__main__":
    print(
        f"{EXPERIMENT_ID}: sensors={SENSORS}, activations={ACTIVATIONS}, "
        f"seeds={SEEDS}, epochs={EPOCHS}, batch={BATCH}, "
        f"target_scaling={TARGET_SCALING}, "
        f"early_stopping={USE_EARLY_STOPPING}, patience={PATIENCE}, "
        f"min_delta={MIN_DELTA:g}; test evaluation disabled"
    )
    run()
