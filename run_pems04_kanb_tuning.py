"""Validation-only training-protocol sweep for the strongest PEMS04 KANBs.

The final PEMS04 test partition has already been evaluated and is deliberately
never evaluated or reported by this runner. Candidate protocols are selected
only from the chronological validation split. Results are written after every
run so the DGX job can be resumed safely.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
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


@dataclass(frozen=True)
class TrainingProtocol:
    protocol_id: str
    batch: int
    initial_lr: float
    schedule: str


# The grid is deliberately small and hypothesis-driven.  It tests the two
# changes most likely to help a trainable nonlinear activation: more optimizer
# updates per epoch and an initially faster learning rate followed by refinement.
PROTOCOLS = (
    TrainingProtocol("control_b512_lr3e4", 512, 3e-4, "constant"),
    TrainingProtocol("b256_lr3e4_plateau", 256, 3e-4, "reduce_on_plateau"),
    TrainingProtocol("b256_lr6e4_plateau", 256, 6e-4, "reduce_on_plateau"),
    TrainingProtocol("b256_lr1e3_plateau", 256, 1e-3, "reduce_on_plateau"),
    TrainingProtocol("b128_lr3e4_plateau", 128, 3e-4, "reduce_on_plateau"),
)
PROTOCOL_BY_ID = {protocol.protocol_id: protocol for protocol in PROTOCOLS}

EXPERIMENT_ID = os.getenv(
    "EXPERIMENT_ID",
    "pems04_kanb_training_sweep_validation_only",
)
SENSORS = env_list(
    "PEMS04_SENSORS",
    ",".join(str(sensor) for sensor in SELECTED_SENSORS),
    int,
)
ACTIVATIONS = env_list("ACTIVATIONS", "kanb17,kanb18,kanb21")
SEEDS = env_list("SEEDS", "0,1,2", int)
REQUESTED_PROTOCOLS = env_list(
    "KANB_TUNING_PROTOCOLS",
    ",".join(protocol.protocol_id for protocol in PROTOCOLS),
)
EPOCHS = int(os.getenv("EPOCHS", "180"))
ADAM_EPSILON = float(os.getenv("ADAM_EPSILON", "1e-5"))
EARLY_STOPPING_PATIENCE = int(os.getenv("PATIENCE", "30"))
EARLY_STOPPING_MIN_DELTA = float(os.getenv("MIN_DELTA", "1e-4"))
LR_FACTOR = float(os.getenv("LR_FACTOR", "0.5"))
LR_PATIENCE = int(os.getenv("LR_PATIENCE", "8"))
LR_MIN = float(os.getenv("LR_MIN", "1e-5"))
LR_MIN_DELTA = float(os.getenv("LR_MIN_DELTA", "1e-4"))
OUT_CSV = Path(
    os.getenv(
        "OUT_CSV",
        f"results/pems04_tuning/{EXPERIMENT_ID}.csv",
    )
)
SUMMARY_CSV = OUT_CSV.with_name(f"{OUT_CSV.stem}_summary.csv")
SELECTION_JSON = OUT_CSV.with_name(f"{OUT_CSV.stem}_selection.json")
MANIFEST_JSON = OUT_CSV.with_suffix(".manifest.json")


def validate_configuration() -> list[TrainingProtocol]:
    if EPOCHS <= 0 or ADAM_EPSILON <= 0:
        raise ValueError("EPOCHS and ADAM_EPSILON must be positive")
    if EARLY_STOPPING_PATIENCE <= LR_PATIENCE:
        raise ValueError("PATIENCE must be greater than LR_PATIENCE")
    if EARLY_STOPPING_MIN_DELTA < 0 or LR_MIN_DELTA < 0:
        raise ValueError("MIN_DELTA values must be non-negative")
    if not 0 < LR_FACTOR < 1 or LR_PATIENCE <= 0 or LR_MIN <= 0:
        raise ValueError("Invalid ReduceLROnPlateau configuration")
    if not SENSORS or not ACTIVATIONS or not SEEDS or not REQUESTED_PROTOCOLS:
        raise ValueError("Sensors, activations, seeds, and protocols cannot be empty")
    if not set(SENSORS).issubset(set(SELECTED_SENSORS)):
        raise ValueError(f"Sensors must be drawn from frozen set {SELECTED_SENSORS}")
    if not set(ACTIVATIONS).issubset({"kanb17", "kanb18", "kanb21"}):
        raise ValueError("This screening runner accepts only KANB activations")
    unknown = sorted(set(REQUESTED_PROTOCOLS).difference(PROTOCOL_BY_ID))
    if unknown:
        raise ValueError(f"Unknown KANB_TUNING_PROTOCOLS: {unknown}")
    if len(set(REQUESTED_PROTOCOLS)) != len(REQUESTED_PROTOCOLS):
        raise ValueError("KANB_TUNING_PROTOCOLS contains duplicates")
    return [PROTOCOL_BY_ID[protocol_id] for protocol_id in REQUESTED_PROTOCOLS]


ACTIVE_PROTOCOLS = validate_configuration()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, destination)


def atomic_json(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, destination)


class GuaranteedBestEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """Restore the best validation weights even when max epochs is reached."""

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


_SOURCE_HASH_CACHE: dict[str, str] | None = None


def source_hashes() -> dict[str, str]:
    global _SOURCE_HASH_CACHE
    if _SOURCE_HASH_CACHE is not None:
        return dict(_SOURCE_HASH_CACHE)
    paths = [
        Path("data/PEMS04/PEMS04.npz"),
        Path("data/PEMS04/PEMS04.csv"),
        Path("pems04_pipeline.py"),
        Path("run_experiments.py"),
        Path(__file__),
    ]
    launcher = Path("run_pems04_kanb_tuning.sh")
    if launcher.exists():
        paths.append(launcher)
    _SOURCE_HASH_CACHE = {str(path): sha256(path) for path in paths}
    return dict(_SOURCE_HASH_CACHE)


def manifest_payload(completed: int, expected: int, state: str) -> dict:
    return {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "validation-only KANB training-protocol screening",
        "state": state,
        "test_metrics_evaluated": False,
        "selection_target": "mean validation relative MAE",
        "sensors": SENSORS,
        "frozen_sensor_set": list(SELECTED_SENSORS),
        "activations": ACTIVATIONS,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "target_scaling": "train_per_horizon_standard",
        "optimizer": {"name": "Adam", "epsilon": ADAM_EPSILON},
        "early_stopping": {
            "monitor": "val_loss",
            "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA,
            "restore_best_weights": True,
        },
        "reduce_on_plateau": {
            "monitor": "val_loss",
            "factor": LR_FACTOR,
            "patience": LR_PATIENCE,
            "min_lr": LR_MIN,
            "min_delta": LR_MIN_DELTA,
        },
        "candidate_protocols": [asdict(protocol) for protocol in ACTIVE_PROTOCOLS],
        "initial_activation_parameters": {
            activation: INIT_PARAMS[activation] for activation in ACTIVATIONS
        },
        "completed_runs": completed,
        "expected_runs": expected,
        "files": source_hashes(),
    }


def training_protocol_signature(protocol: TrainingProtocol) -> str:
    return (
        f"batch={protocol.batch};initial_lr={protocol.initial_lr:g};"
        f"schedule={protocol.schedule};lr_factor={LR_FACTOR:g};"
        f"lr_patience={LR_PATIENCE};lr_min={LR_MIN:g};"
        f"early_stopping_patience={EARLY_STOPPING_PATIENCE};"
        f"early_stopping_min_delta={EARLY_STOPPING_MIN_DELTA:g}"
    )


def get_train_validation_arrays(prepared: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Materialize only the two splits allowed during protocol selection."""
    all_horizons_valid = prepared["valid"].all(axis=1)
    arrays = {}
    for split in ("train", "val"):
        mask = prepared["split"].eq(split) & all_horizons_valid
        arrays[split] = (
            prepared["X"].loc[mask].to_numpy("float32"),
            prepared["Y"].loc[mask].to_numpy("float32"),
        )
    return arrays


def train_once(
    datasets: dict,
    sensor_id: int,
    activation: str,
    seed: int,
    protocol: TrainingProtocol,
) -> dict:
    prepared = datasets[("PEMS04", sensor_id)]
    arrays = get_train_validation_arrays(prepared)
    X_train, y_train = arrays["train"]
    X_validation, y_validation = arrays["val"]

    target_center = y_train.mean(axis=0)
    target_scale = y_train.std(axis=0)
    target_scale = np.where(target_scale > 1e-6, target_scale, 1.0)
    y_train_scaled = (y_train - target_center) / target_scale
    y_validation_scaled = (y_validation - target_center) / target_scale

    tf.keras.utils.set_random_seed(seed)
    model, activation_layers = build_model(X_train.shape[1], activation)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=protocol.initial_lr,
            epsilon=ADAM_EPSILON,
        ),
        loss="mae",
    )

    callbacks: list[tf.keras.callbacks.Callback] = []
    if protocol.schedule == "reduce_on_plateau":
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=LR_FACTOR,
                patience=LR_PATIENCE,
                min_lr=LR_MIN,
                min_delta=LR_MIN_DELTA,
                verbose=0,
            )
        )
    early_stopping = GuaranteedBestEarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        restore_best_weights=True,
        verbose=0,
    )
    lr_trace = LearningRateTrace()
    callbacks.extend([early_stopping, lr_trace])

    started = time.time()
    history = model.fit(
        X_train,
        y_train_scaled,
        validation_data=(X_validation, y_validation_scaled),
        epochs=EPOCHS,
        batch_size=protocol.batch,
        callbacks=callbacks,
        verbose=0,
    )
    train_time = time.time() - started

    epochs_ran = len(history.history["loss"])
    history_best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    selected_epoch = int(
        getattr(early_stopping, "best_epoch", history_best_epoch - 1) + 1
    )
    if early_stopping.best_weights is None:
        raise RuntimeError("Early stopping did not retain validation-selected weights")

    validation_prediction_scaled = model.predict(X_validation, verbose=0)
    validation_prediction = np.maximum(
        0.0,
        validation_prediction_scaled * target_scale + target_center,
    )
    validation_mae = np.abs(y_validation - validation_prediction).mean(axis=0)
    validation_persistence = persistence_mae(prepared, "val")
    relative_mae = float(validation_mae.mean() / validation_persistence.mean())
    lr_reductions = int(
        sum(
            current < previous * (1.0 - 1e-9)
            for previous, current in zip(lr_trace.values, lr_trace.values[1:])
        )
    )

    record = {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "validation_only_kanb_training_sweep",
        "status": "ok",
        "test_metrics_evaluated": False,
        "region": "PEMS04",
        "grid_id": sensor_id,
        "activation": activation,
        "seed": seed,
        "protocol_id": protocol.protocol_id,
        "training_protocol_signature": training_protocol_signature(protocol),
        "epochs_requested": EPOCHS,
        "epochs_ran": epochs_ran,
        "selected_weights_epoch": selected_epoch,
        "history_best_epoch": history_best_epoch,
        "early_stopped": bool(epochs_ran < EPOCHS),
        "weights_restored_from_best_validation_epoch": True,
        "batch": protocol.batch,
        "learning_rate_initial": protocol.initial_lr,
        "learning_rate_final": float(lr_trace.values[-1]),
        "lr_schedule": protocol.schedule,
        "lr_reductions": lr_reductions,
        "adam_epsilon": ADAM_EPSILON,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "target_scaling": "train_per_horizon_standard",
        "target_center": json.dumps(target_center.astype(float).tolist()),
        "target_scale": json.dumps(target_scale.astype(float).tolist()),
        "initial_params": json.dumps(INIT_PARAMS[activation], sort_keys=True),
        "final_params": json.dumps(
            [activation_params(layer) for layer in activation_layers],
            sort_keys=True,
        ),
        "val_relative_mae": relative_mae,
        "val_skill_persistence": float(1.0 - relative_mae),
        "val_loss_scaled_best": float(np.min(history.history["val_loss"])),
        "val_loss_scaled_final": float(history.history["val_loss"][-1]),
        "train_time_s": round(train_time, 1),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_validation)),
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
        "protocol_id",
        "grid_id",
        "activation",
        "seed",
        "status",
        "test_metrics_evaluated",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Cannot resume CSV; missing columns: {missing}")
    if not frame["experiment_id"].astype(str).eq(EXPERIMENT_ID).all():
        raise ValueError("Cannot resume CSV from a different experiment")
    if frame["test_metrics_evaluated"].astype(str).str.lower().isin({"true", "1"}).any():
        raise ValueError("Refusing to resume a file containing test evaluation")


def summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if frame.empty:
        return pd.DataFrame(), {"state": "no_successful_runs"}
    ok = frame.loc[frame["status"].eq("ok")].copy()
    if ok.empty:
        return pd.DataFrame(), {"state": "no_successful_runs"}

    summary = (
        ok.groupby(["protocol_id", "activation"], as_index=False)
        .agg(
            runs=("val_relative_mae", "size"),
            sensors=("grid_id", "nunique"),
            seeds=("seed", "nunique"),
            mean_val_relative_mae=("val_relative_mae", "mean"),
            sd_val_relative_mae=("val_relative_mae", "std"),
            mean_selected_epoch=("selected_weights_epoch", "mean"),
            mean_epochs_ran=("epochs_ran", "mean"),
            mean_train_time_s=("train_time_s", "mean"),
        )
        .sort_values(["activation", "mean_val_relative_mae", "protocol_id"])
        .reset_index(drop=True)
    )
    summary["rank_within_activation"] = summary.groupby("activation")[
        "mean_val_relative_mae"
    ].rank(method="min")

    control = summary.loc[
        summary["protocol_id"].eq("control_b512_lr3e4"),
        ["activation", "mean_val_relative_mae"],
    ].rename(columns={"mean_val_relative_mae": "control_mean_val_relative_mae"})
    summary = summary.merge(control, on="activation", how="left")
    summary["improvement_vs_control_pct"] = 100.0 * (
        summary["control_mean_val_relative_mae"]
        - summary["mean_val_relative_mae"]
    ) / summary["control_mean_val_relative_mae"]

    expected_pairs = len(SENSORS) * len(SEEDS)
    eligible = summary.loc[summary["runs"].eq(expected_pairs)].copy()
    winners = (
        eligible.sort_values(["activation", "mean_val_relative_mae"])
        .groupby("activation", as_index=False)
        .first()
    )
    selection = {
        "selection_uses_test_metrics": False,
        "expected_pairs_per_activation_protocol": expected_pairs,
        "complete_protocols_only": True,
        "winners": winners[
            [
                "activation",
                "protocol_id",
                "mean_val_relative_mae",
                "improvement_vs_control_pct",
            ]
        ].to_dict("records"),
    }
    return summary, selection


def persist_state(results: list[dict], expected: int, state: str) -> None:
    frame = pd.DataFrame(results)
    if not frame.empty:
        atomic_csv(frame, OUT_CSV)
    summary, selection = summarize(frame)
    if not summary.empty:
        atomic_csv(summary, SUMMARY_CSV)
    selection["experiment_id"] = EXPERIMENT_ID
    selection["state"] = state
    atomic_json(selection, SELECTION_JSON)
    successful = int(frame.get("status", pd.Series(dtype=str)).eq("ok").sum())
    atomic_json(manifest_payload(successful, expected, state), MANIFEST_JSON)


def run() -> pd.DataFrame:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    expected = (
        len(ACTIVE_PROTOCOLS) * len(SENSORS) * len(ACTIVATIONS) * len(SEEDS)
    )
    if OUT_CSV.exists() and OUT_CSV.stat().st_size > 0:
        existing = pd.read_csv(OUT_CSV)
        validate_resume(existing)
        results = existing.to_dict("records")
    else:
        results = []

    completed = {
        (
            str(row["protocol_id"]),
            int(row["grid_id"]),
            str(row["activation"]),
            int(row["seed"]),
        )
        for row in results
        if row.get("status") == "ok"
    }
    persist_state(results, expected, "running")
    datasets = build_datasets(sensors=SENSORS)

    for protocol in ACTIVE_PROTOCOLS:
        for sensor_id in SENSORS:
            for activation in ACTIVATIONS:
                for seed in SEEDS:
                    key = (protocol.protocol_id, sensor_id, activation, seed)
                    if key in completed:
                        print(f"skip completed {key}", flush=True)
                        continue
                    print(
                        f"run protocol={protocol.protocol_id} sensor={sensor_id} "
                        f"activation={activation} seed={seed}",
                        flush=True,
                    )
                    tf.keras.backend.clear_session()
                    gc.collect()
                    try:
                        record = train_once(
                            datasets=datasets,
                            sensor_id=sensor_id,
                            activation=activation,
                            seed=seed,
                            protocol=protocol,
                        )
                        print(
                            f"  ok {record['train_time_s']}s | "
                            f"val_relative_mae={record['val_relative_mae']:.6f} | "
                            f"best_epoch={record['selected_weights_epoch']} | "
                            f"lr_reductions={record['lr_reductions']}",
                            flush=True,
                        )
                    except Exception as exc:
                        record = {
                            "experiment_id": EXPERIMENT_ID,
                            "purpose": "validation_only_kanb_training_sweep",
                            "status": "FAIL",
                            "test_metrics_evaluated": False,
                            "region": "PEMS04",
                            "grid_id": sensor_id,
                            "activation": activation,
                            "seed": seed,
                            "protocol_id": protocol.protocol_id,
                            "training_protocol_signature": training_protocol_signature(
                                protocol
                            ),
                            "error": repr(exc),
                        }
                        print(f"  FAIL {exc!r}", flush=True)
                    tf.keras.backend.clear_session()
                    gc.collect()
                    results.append(record)
                    persist_state(results, expected, "running")

    frame = pd.DataFrame(results)
    successful = int(frame["status"].eq("ok").sum())
    state = "complete" if successful == expected else "complete_with_failures"
    persist_state(results, expected, state)
    summary = pd.read_csv(SUMMARY_CSV)
    print("\nValidation-only KANB training sweep")
    print(
        summary[
            [
                "activation",
                "protocol_id",
                "runs",
                "mean_val_relative_mae",
                "improvement_vs_control_pct",
                "rank_within_activation",
            ]
        ].to_string(index=False)
    )
    print(f"\nSelection report: {SELECTION_JSON}")
    print("Test evaluation: disabled")
    return frame


if __name__ == "__main__":
    print(
        f"{EXPERIMENT_ID}: protocols={REQUESTED_PROTOCOLS}, sensors={SENSORS}, "
        f"activations={ACTIVATIONS}, seeds={SEEDS}, epochs={EPOCHS}; "
        "test evaluation disabled"
    )
    run()
