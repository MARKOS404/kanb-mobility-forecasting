"""One-time final-test evaluation for the frozen PEMS04 protocol.

This file intentionally refuses to run unless the complete validation evidence
is present, all source/data hashes still match, and the caller supplies the
explicit final-test confirmation phrase. Model selection and early stopping use
validation only; test predictions are produced after the best validation
weights have been restored.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import os
import time
from pathlib import Path


CONFIRMATION_PHRASE = "I_CONFIRM_FINAL_TEST"
EXPERIMENT_ID = "pems04_final_test_early_stopping_e150_seeds5"
VALIDATION_EXPERIMENT_ID = "pems04_full_early_stopping_e150_seeds5"
VALIDATION_CSV = Path(
    "results/pems04_full/pems04_full_early_stopping_e150_seeds5.csv"
)
VALIDATION_MANIFEST = VALIDATION_CSV.with_suffix(".manifest.json")
OUT_CSV = Path(
    "results/pems04_final/pems04_final_test_early_stopping_e150_seeds5.csv"
)

SENSORS = (202, 289, 303, 2, 106)
ACTIVATIONS = (
    "kanb17",
    "kanb18",
    "kanb21",
    "relu",
    "gelu",
    "parametricgelu",
)
SEEDS = (0, 1, 2, 3, 4)
MAX_EPOCHS = 150
BATCH = 512
LR = 3e-4
ADAM_EPSILON = 1e-5
PATIENCE = 20
MIN_DELTA = 1e-4
PROTOCOL_ID = (
    "early_stopping=1;patience=20;min_delta=0.0001;"
    "restore_best_weights=1"
)

# Freeze every environment-sensitive model/training setting before importing
# the thesis implementation. A conflicting inherited value is treated as an
# error instead of being silently ignored.
FROZEN_ENV = {
    "EXPERIMENT_ID": EXPERIMENT_ID,
    "PEMS04_SENSORS": ",".join(map(str, SENSORS)),
    "ACTIVATIONS": ",".join(ACTIVATIONS),
    "SEEDS": ",".join(map(str, SEEDS)),
    "EPOCHS": str(MAX_EPOCHS),
    "BATCH": str(BATCH),
    "LR": "3e-4",
    "ADAM_EPSILON": "1e-5",
    "TARGET_SCALING": "train_per_horizon_standard",
    "USE_EARLY_STOPPING": "1",
    "PATIENCE": str(PATIENCE),
    "MIN_DELTA": "1e-4",
    "OUT_CSV": OUT_CSV.as_posix(),
    "D_MODEL": "64",
    "N_LAYERS": "2",
    "N_HEADS": "4",
    "FF_DIM": "128",
    "DROPOUT": "0.1",
    "KANB17_YP1": "-0.5",
    "KANB17_A": "3.0",
    "KANB18_YP1": "-0.1",
    "KANB18_YP2": "-0.2",
    "KANB21_YP1": "-0.5",
    "KANB21_A": "3.0",
    "KANB21_B": "1.0",
}
for env_name, frozen_value in FROZEN_ENV.items():
    inherited_value = os.getenv(env_name)
    if inherited_value is not None and inherited_value != frozen_value:
        raise RuntimeError(
            f"Frozen setting {env_name}={frozen_value!r}, but the environment "
            f"contains {inherited_value!r}"
        )
    os.environ[env_name] = frozen_value

import numpy as np
import pandas as pd
import tensorflow as tf

from pems04_pipeline import SELECTED_SENSORS, build_datasets
from run_experiments import (
    D_MODEL,
    DROPOUT,
    FF_DIM,
    INIT_PARAMS,
    N_HEADS,
    N_LAYERS,
    activation_params,
    build_model,
    get_split_arrays,
    persistence_mae,
)
from run_pems04_smoke import GuaranteedBestEarlyStopping


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_paths() -> dict[str, Path]:
    paths = {
        "PEMS04.npz": Path("data/PEMS04/PEMS04.npz"),
        "PEMS04.csv": Path("data/PEMS04/PEMS04.csv"),
        "pems04_pipeline.py": Path("pems04_pipeline.py"),
        "run_pems04_smoke.py": Path("run_pems04_smoke.py"),
        "run_experiments.py": Path("run_experiments.py"),
        "run_pems04_full.sh": Path("run_pems04_full.sh"),
    }
    return paths


def validate_frozen_protocol() -> tuple[str, str]:
    """Validate the complete sealed-test validation evidence and source hashes."""
    if os.getenv("CONFIRM_FINAL_TEST") != CONFIRMATION_PHRASE:
        raise RuntimeError(
            "Final test is sealed. Set CONFIRM_FINAL_TEST exactly to "
            f"{CONFIRMATION_PHRASE!r} only after the protocol is frozen."
        )
    if not VALIDATION_CSV.is_file() or not VALIDATION_MANIFEST.is_file():
        raise FileNotFoundError(
            "Complete validation CSV/manifest must exist before final testing"
        )

    validation = pd.read_csv(VALIDATION_CSV)
    manifest = json.loads(VALIDATION_MANIFEST.read_text(encoding="utf-8"))
    expected_keys = set(itertools.product(SENSORS, ACTIVATIONS, SEEDS))
    actual_keys = set(
        validation[["grid_id", "activation", "seed"]]
        .itertuples(index=False, name=None)
    )

    if len(validation) != 150 or actual_keys != expected_keys:
        raise RuntimeError("Validation evidence is not the frozen 150-run matrix")
    if validation.duplicated(["grid_id", "activation", "seed"]).any():
        raise RuntimeError("Validation evidence contains duplicate run keys")
    if not validation["status"].eq("ok").all():
        raise RuntimeError("Validation evidence contains failed runs")
    if not validation["training_protocol_id"].eq(PROTOCOL_ID).all():
        raise RuntimeError("Validation evidence uses a different training protocol")
    if not validation["weights_restored_from_best_validation_epoch"].all():
        raise RuntimeError("Not every validation run restored its selected weights")
    if validation["evaluate_test"].any() or validation["test_metrics_evaluated"].any():
        raise RuntimeError("Validation evidence unexpectedly contains test evaluation")
    if manifest.get("experiment_id") != VALIDATION_EXPERIMENT_ID:
        raise RuntimeError("Unexpected validation experiment identifier")
    if manifest.get("test_metrics_evaluated") is not False:
        raise RuntimeError("Validation manifest does not declare a sealed test set")
    if manifest.get("sensors") != list(SENSORS):
        raise RuntimeError("Validation sensor order differs from the frozen protocol")
    if manifest.get("activations") != list(ACTIVATIONS):
        raise RuntimeError("Validation activations differ from the frozen protocol")
    if manifest.get("seeds") != list(SEEDS):
        raise RuntimeError("Validation seeds differ from the frozen protocol")
    if manifest.get("training_control", {}).get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("Validation manifest training protocol differs")

    for file_name, expected_hash in manifest.get("files", {}).items():
        path = source_paths().get(file_name)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Manifest source is unavailable: {file_name}")
        if sha256(path) != expected_hash:
            raise RuntimeError(f"Source hash changed after validation: {file_name}")

    if tuple(SELECTED_SENSORS) != SENSORS:
        raise RuntimeError("Pipeline frozen sensor set has changed")
    expected_model = (64, 2, 4, 128, 0.1)
    if (D_MODEL, N_LAYERS, N_HEADS, FF_DIM, DROPOUT) != expected_model:
        raise RuntimeError("Imported model shape differs from the frozen protocol")
    expected_init = {
        "kanb17": {"yp1": -0.5, "a": 3.0},
        "kanb18": {"yp1": -0.1, "yp2": -0.2},
        "kanb21": {"yp1": -0.5, "a": 3.0, "b": 1.0},
    }
    if INIT_PARAMS != expected_init:
        raise RuntimeError("KANB initial parameters differ from validation")

    return sha256(VALIDATION_CSV), sha256(VALIDATION_MANIFEST)


def write_json_atomically(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_results_atomically(results: list[dict]) -> None:
    temporary = OUT_CSV.with_suffix(OUT_CSV.suffix + ".tmp")
    pd.DataFrame(results).to_csv(temporary, index=False)
    os.replace(temporary, OUT_CSV)


def write_manifest(
    validation_csv_hash: str,
    validation_manifest_hash: str,
    completed_runs: int,
    state: str,
) -> None:
    files = {name: sha256(path) for name, path in source_paths().items()}
    files[Path(__file__).name] = sha256(__file__)
    launch_script = Path("run_pems04_final_test.sh")
    if launch_script.is_file():
        files[launch_script.name] = sha256(launch_script)
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "purpose": "one-time final test for the frozen PEMS04 protocol",
        "protocol_frozen": True,
        "test_evaluation_authorized": True,
        "state": state,
        "expected_runs": 150,
        "completed_ok_runs": completed_runs,
        "sensors": list(SENSORS),
        "activations": list(ACTIVATIONS),
        "seeds": list(SEEDS),
        "maximum_epochs": MAX_EPOCHS,
        "batch": BATCH,
        "optimizer": {
            "name": "Adam",
            "learning_rate": LR,
            "epsilon": ADAM_EPSILON,
        },
        "target_scaling": "train_per_horizon_standard",
        "training_control": {
            "protocol_id": PROTOCOL_ID,
            "monitor": "val_loss",
            "mode": "min",
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "restore_best_weights": True,
        },
        "validation_evidence": {
            "csv": VALIDATION_CSV.as_posix(),
            "csv_sha256": validation_csv_hash,
            "manifest": VALIDATION_MANIFEST.as_posix(),
            "manifest_sha256": validation_manifest_hash,
        },
        "files": files,
    }
    write_json_atomically(OUT_CSV.with_suffix(".manifest.json"), payload)


def train_and_evaluate(
    datasets: dict,
    sensor_id: int,
    activation: str,
    seed: int,
) -> dict:
    prepared = datasets[("PEMS04", sensor_id)]
    arrays = get_split_arrays(prepared)
    X_train, y_train = arrays["train"]
    X_validation, y_validation = arrays["val"]
    X_test, y_test = arrays["test"]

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
    early_stopping = GuaranteedBestEarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        restore_best_weights=True,
        verbose=0,
    )
    start = time.time()
    history = model.fit(
        X_train,
        y_train_scaled,
        validation_data=(X_validation, y_validation_scaled),
        epochs=MAX_EPOCHS,
        batch_size=BATCH,
        callbacks=[early_stopping],
        verbose=0,
    )
    train_time = time.time() - start

    epochs_ran = len(history.history["loss"])
    raw_best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    if early_stopping.best_weights is None:
        raise RuntimeError("Early stopping did not retain best validation weights")
    selected_epoch = int(
        getattr(early_stopping, "best_epoch", raw_best_epoch - 1) + 1
    )
    selected_validation_loss = float(
        model.evaluate(X_validation, y_validation_scaled, verbose=0)
    )

    def evaluate_split(split_name: str, X: np.ndarray, y: np.ndarray) -> dict:
        prediction_scaled = model.predict(X, verbose=0)
        prediction = np.maximum(
            0.0,
            prediction_scaled * target_scale + target_center,
        )
        model_mae = np.abs(y - prediction).mean(axis=0)
        persistence = persistence_mae(prepared, split_name)
        relative_mae = float(model_mae.mean() / persistence.mean())
        return {
            "model_mae": model_mae,
            "persistence_mae": persistence,
            "relative_mae": relative_mae,
            "skill": float(1.0 - relative_mae),
        }

    validation_metrics = evaluate_split(
        "val", X_validation, y_validation
    )
    # This is the only call that produces final-test predictions and metrics.
    test_metrics = evaluate_split("test", X_test, y_test)

    record = {
        "region": "PEMS04",
        "grid_id": sensor_id,
        "activation": activation,
        "seed": seed,
        "epochs_requested": MAX_EPOCHS,
        "epochs_ran": epochs_ran,
        "batch": BATCH,
        "learning_rate": LR,
        "adam_epsilon": ADAM_EPSILON,
        "target_scaling": "train_per_horizon_standard",
        "target_center": json.dumps(target_center.astype(float).tolist()),
        "target_scale": json.dumps(target_scale.astype(float).tolist()),
        "train_time_s": round(train_time, 1),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_validation)),
        "n_test": int(len(y_test)),
        "evaluate_test": True,
        "test_metrics_evaluated": True,
        "training_protocol_id": PROTOCOL_ID,
        "use_early_stopping": True,
        "early_stopping_patience": PATIENCE,
        "early_stopping_min_delta": MIN_DELTA,
        "early_stopped": bool(epochs_ran < MAX_EPOCHS),
        "weights_restored_from_best_validation_epoch": True,
        "selected_weights_epoch": selected_epoch,
        "val_loss_scaled_selected_weights": selected_validation_loss,
        "val_loss_scaled_final": float(history.history["val_loss"][-1]),
        "val_loss_scaled_best": float(np.min(history.history["val_loss"])),
        "val_loss_scaled_best_epoch": raw_best_epoch,
        "final_params": json.dumps(
            [activation_params(layer) for layer in activation_layers],
            sort_keys=True,
        ),
        "val_relative_mae": validation_metrics["relative_mae"],
        "val_skill_persistence": validation_metrics["skill"],
        "test_relative_mae": test_metrics["relative_mae"],
        "test_skill_persistence": test_metrics["skill"],
        "experiment_id": EXPERIMENT_ID,
        "status": "ok",
        "purpose": "final_test",
        "feature_count": prepared["X"].shape[1],
        "neighbours": json.dumps(prepared["metadata"]["neighbours"]),
    }
    for horizon_index in range(6):
        horizon = horizon_index + 1
        record[f"val_mae_t{horizon}_model"] = float(
            validation_metrics["model_mae"][horizon_index]
        )
        record[f"val_mae_t{horizon}_pers"] = float(
            validation_metrics["persistence_mae"][horizon_index]
        )
        record[f"test_mae_t{horizon}_model"] = float(
            test_metrics["model_mae"][horizon_index]
        )
        record[f"test_mae_t{horizon}_pers"] = float(
            test_metrics["persistence_mae"][horizon_index]
        )
    return record


def run() -> pd.DataFrame:
    validation_csv_hash, validation_manifest_hash = validate_frozen_protocol()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if OUT_CSV.is_file() and OUT_CSV.stat().st_size > 0:
        results = pd.read_csv(OUT_CSV).to_dict("records")
    else:
        results = []

    completed = {
        (int(row["grid_id"]), str(row["activation"]), int(row["seed"]))
        for row in results
        if row.get("status") == "ok"
        and str(row.get("training_protocol_id")) == PROTOCOL_ID
        and str(row.get("test_metrics_evaluated")).lower() in {"true", "1"}
    }
    write_manifest(
        validation_csv_hash,
        validation_manifest_hash,
        completed_runs=len(completed),
        state="in_progress",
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
                    f"final test sensor={sensor_id} activation={activation} "
                    f"seed={seed}",
                    flush=True,
                )
                tf.keras.backend.clear_session()
                gc.collect()
                try:
                    record = train_and_evaluate(
                        datasets=datasets,
                        sensor_id=sensor_id,
                        activation=activation,
                        seed=seed,
                    )
                    print(
                        f"  ok {record['train_time_s']}s | "
                        f"test_relative_mae={record['test_relative_mae']:.4f}",
                        flush=True,
                    )
                except Exception as exc:
                    record = {
                        "region": "PEMS04",
                        "grid_id": sensor_id,
                        "activation": activation,
                        "seed": seed,
                        "epochs_requested": MAX_EPOCHS,
                        "training_protocol_id": PROTOCOL_ID,
                        "evaluate_test": True,
                        "test_metrics_evaluated": False,
                        "experiment_id": EXPERIMENT_ID,
                        "status": "FAIL",
                        "purpose": "final_test",
                        "error": repr(exc),
                    }
                    print(f"  FAIL {exc!r}", flush=True)

                results = [
                    row
                    for row in results
                    if (
                        int(row.get("grid_id", -1)),
                        str(row.get("activation", "")),
                        int(row.get("seed", -1)),
                    )
                    != key
                ]
                results.append(record)
                write_results_atomically(results)
                completed = {
                    (int(row["grid_id"]), str(row["activation"]), int(row["seed"]))
                    for row in results
                    if row.get("status") == "ok"
                }
                write_manifest(
                    validation_csv_hash,
                    validation_manifest_hash,
                    completed_runs=len(completed),
                    state="in_progress",
                )
                tf.keras.backend.clear_session()
                gc.collect()

    frame = pd.DataFrame(results)
    ok = frame[frame["status"] == "ok"].copy()
    complete = len(ok) == 150 and len(frame) == 150
    write_manifest(
        validation_csv_hash,
        validation_manifest_hash,
        completed_runs=len(ok),
        state="complete" if complete else "incomplete",
    )
    if not ok.empty:
        summary = (
            ok.groupby("activation", as_index=False)
            .agg(
                runs=("grid_id", "size"),
                mean_val_relative_mae=("val_relative_mae", "mean"),
                mean_test_relative_mae=("test_relative_mae", "mean"),
                mean_test_skill=("test_skill_persistence", "mean"),
                total_train_time_s=("train_time_s", "sum"),
            )
            .sort_values("mean_test_relative_mae")
        )
        print("\nFrozen final-test summary")
        print(summary.to_string(index=False))
    if not complete:
        raise RuntimeError(
            f"Final test incomplete: {len(ok)}/150 successful runs; rerun to resume"
        )
    return frame


if __name__ == "__main__":
    run()
