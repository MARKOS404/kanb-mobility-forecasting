"""Leakage-safe PEMS04 preparation for the KANB forecasting experiments.

The raw files remain unchanged under ``data/PEMS04``.  This module creates one
feature-tokenized forecasting problem per selected sensor, using only values
available at the forecast origin.  It intentionally does not evaluate models
or inspect test performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


EXPECTED_SHAPE = (16_992, 307, 3)
FEATURE_NAMES = ("flow", "occupancy", "speed")
FLOW_CHANNEL = 0
HORIZONS = np.arange(1, 7, dtype=int)
RECENT_LAGS = np.arange(12, dtype=int)
SEASONAL_LAGS = np.array([288, 2016], dtype=int)
MAX_NEIGHBOURS = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

# Frozen after training-only persistence screening and validation-only
# Ridge-versus-HistGradientBoosting screening in pems04_dataset_overview.ipynb.
# No test metric was used in this choice.
SELECTED_SENSORS = (202, 289, 303, 2, 106)


@dataclass(frozen=True)
class RawPEMS04:
    data: np.ndarray
    edges: pd.DataFrame
    timestamps: pd.DatetimeIndex


def load_raw(base: str | Path = "data/PEMS04") -> RawPEMS04:
    """Load and validate the unchanged PEMS04 tensor and graph edge list."""
    base = Path(base)
    archive = np.load(base / "PEMS04.npz")
    if archive.files != ["data"]:
        raise ValueError(f"Expected NPZ key ['data']; found {archive.files}")
    data = archive["data"]
    edges = pd.read_csv(base / "PEMS04.csv")

    if data.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected PEMS04 shape {EXPECTED_SHAPE}; found {data.shape}")
    if list(edges.columns) != ["from", "to", "cost"]:
        raise ValueError(f"Unexpected graph columns: {edges.columns.tolist()}")
    if not np.isfinite(data).all():
        raise ValueError("PEMS04 tensor contains NaN or infinite values")
    if not np.isfinite(edges[["from", "to", "cost"]].to_numpy()).all():
        raise ValueError("PEMS04 graph contains non-finite values")
    if (edges[["from", "to"]].to_numpy() < 0).any():
        raise ValueError("PEMS04 graph contains negative sensor identifiers")
    if (edges[["from", "to"]].to_numpy() >= data.shape[1]).any():
        raise ValueError("PEMS04 graph references a sensor outside the tensor")

    timestamps = pd.date_range("2018-01-01", periods=data.shape[0], freq="5min")
    if timestamps[-1] != pd.Timestamp("2018-02-28 23:55:00"):
        raise AssertionError("Reconstructed PEMS04 timeline has an unexpected end")
    return RawPEMS04(data=data, edges=edges, timestamps=timestamps)


def neighbours_for(
    edges: pd.DataFrame,
    sensor_id: int,
    max_neighbours: int = MAX_NEIGHBOURS,
) -> list[int]:
    """Return up to ``max_neighbours`` deterministic graph neighbours."""
    outgoing = (
        edges.loc[edges["from"] == sensor_id, ["to", "cost"]]
        .rename(columns={"to": "neighbour"})
    )
    incoming = (
        edges.loc[edges["to"] == sensor_id, ["from", "cost"]]
        .rename(columns={"from": "neighbour"})
    )
    candidates = pd.concat([outgoing, incoming], ignore_index=True)
    candidates = candidates[candidates["neighbour"] != sensor_id]
    candidates = candidates.groupby("neighbour", as_index=False)["cost"].min()
    candidates = candidates.sort_values(["cost", "neighbour"])
    return candidates["neighbour"].head(max_neighbours).astype(int).tolist()


def build_sensor_arrays(
    raw: RawPEMS04,
    sensor_id: int,
    max_neighbours: int = MAX_NEIGHBOURS,
) -> dict:
    """Build unscaled features, six labels, and chronological split masks."""
    if not 0 <= sensor_id < raw.data.shape[1]:
        raise ValueError(f"Sensor {sensor_id} is outside [0, {raw.data.shape[1] - 1}]")

    max_lag = int(SEASONAL_LAGS.max())
    max_horizon = int(HORIZONS.max())
    origins = np.arange(max_lag, len(raw.data) - max_horizon, dtype=int)
    neighbours = neighbours_for(raw.edges, sensor_id, max_neighbours=max_neighbours)

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []

    for lag in RECENT_LAGS:
        blocks.append(raw.data[origins - lag, sensor_id, :])
        feature_names.extend(f"target_{name}_lag_{lag}" for name in FEATURE_NAMES)

    for neighbour_id in neighbours:
        for lag in RECENT_LAGS:
            # Neighbouring flow mirrors the neighbouring vessel-count inputs in
            # the existing thesis pipeline without tripling spatial tokens.
            blocks.append(raw.data[origins - lag, neighbour_id, FLOW_CHANNEL])
            feature_names.append(f"neighbour_{neighbour_id}_flow_lag_{lag}")

    for lag in SEASONAL_LAGS:
        blocks.append(raw.data[origins - lag, sensor_id, :])
        feature_names.extend(f"target_{name}_lag_{lag}" for name in FEATURE_NAMES)

    origin_times = raw.timestamps[origins]
    minute_of_day = origin_times.hour * 60 + origin_times.minute
    day_of_week = origin_times.dayofweek
    calendar = np.column_stack(
        [
            np.sin(2 * np.pi * minute_of_day / (24 * 60)),
            np.cos(2 * np.pi * minute_of_day / (24 * 60)),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7),
            (day_of_week >= 5).astype(float),
        ]
    )
    blocks.append(calendar)
    feature_names.extend(
        ["time_sin", "time_cos", "weekday_sin", "weekday_cos", "is_weekend"]
    )

    X = np.column_stack(blocks).astype(np.float32)
    flow = raw.data[:, :, FLOW_CHANNEL]
    Y = np.column_stack(
        [flow[origins + horizon, sensor_id] for horizon in HORIZONS]
    ).astype(np.float32)
    y_now = flow[origins, sensor_id].astype(np.float32)

    train_end = int(len(raw.data) * TRAIN_FRACTION)
    validation_end = int(
        len(raw.data) * (TRAIN_FRACTION + VALIDATION_FRACTION)
    )
    train_mask = (origins < train_end) & (origins + max_horizon < train_end)
    validation_mask = (
        (origins >= train_end) & (origins + max_horizon < validation_end)
    )
    test_mask = (
        (origins >= validation_end) & (origins + max_horizon < len(raw.data))
    )

    if X.shape[1] != len(feature_names):
        raise AssertionError("Feature-name count does not match the feature matrix")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Prepared features or labels contain non-finite values")
    if np.any(train_mask & validation_mask) or np.any(train_mask & test_mask):
        raise AssertionError("Training split overlaps another split")
    if np.any(validation_mask & test_mask):
        raise AssertionError("Validation and test splits overlap")
    if not np.all(origins[train_mask] + max_horizon < train_end):
        raise AssertionError("A training target crosses the validation boundary")
    if not np.all(origins[validation_mask] + max_horizon < validation_end):
        raise AssertionError("A validation target crosses the test boundary")

    return {
        "X": X,
        "Y": Y,
        "y_now": y_now,
        "origins": origins,
        "origin_times": origin_times,
        "feature_names": feature_names,
        "neighbours": neighbours,
        "train_mask": train_mask,
        "validation_mask": validation_mask,
        "test_mask": test_mask,
        "train_end": train_end,
        "validation_end": validation_end,
    }


def prepare_sensor(raw: RawPEMS04, sensor_id: int) -> dict:
    """Return a sensor in the dictionary format consumed by ``run_once``.

    Scaling is fitted on eligible training rows only. Boundary rows whose
    furthest horizon would cross into another split are removed entirely.
    """
    arrays = build_sensor_arrays(raw, sensor_id)
    keep = (
        arrays["train_mask"]
        | arrays["validation_mask"]
        | arrays["test_mask"]
    )
    X_raw = arrays["X"]
    scaler = StandardScaler().fit(X_raw[arrays["train_mask"]])
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    index = pd.DatetimeIndex(arrays["origin_times"][keep], name="timestamp")
    X = pd.DataFrame(
        X_scaled[keep],
        index=index,
        columns=arrays["feature_names"],
    )
    Y = pd.DataFrame(
        arrays["Y"][keep],
        index=index,
        columns=[f"y_t+{h}" for h in HORIZONS],
    )
    valid = pd.DataFrame(
        True,
        index=index,
        columns=[f"ok_t+{h}" for h in HORIZONS],
    )
    y_now = pd.Series(arrays["y_now"][keep], index=index, name="flow")

    split_values = np.empty(int(keep.sum()), dtype=object)
    kept_origins = arrays["origins"][keep]
    split_values[kept_origins < arrays["train_end"]] = "train"
    split_values[
        (kept_origins >= arrays["train_end"])
        & (kept_origins < arrays["validation_end"])
    ] = "val"
    split_values[kept_origins >= arrays["validation_end"]] = "test"
    split = pd.Series(split_values, index=index, name="split")

    expected_counts = {"train": 9872, "val": 2543, "test": 2543}
    actual_counts = split.value_counts().to_dict()
    if actual_counts != expected_counts:
        raise AssertionError(
            f"Unexpected PEMS04 split counts: {actual_counts}; expected {expected_counts}"
        )
    if not np.isfinite(X.to_numpy()).all():
        raise AssertionError("Scaled PEMS04 inputs contain non-finite values")

    return {
        "X": X,
        "Y": Y,
        "valid": valid,
        "split": split,
        "y_now": y_now,
        "target_series": y_now,
        "scaler": scaler,
        "metadata": {
            "sensor_id": int(sensor_id),
            "neighbours": arrays["neighbours"],
            "feature_count": int(X.shape[1]),
            "feature_names": arrays["feature_names"],
            "selection_used_test_metrics": False,
        },
    }


def build_datasets(
    base: str | Path = "data/PEMS04",
    sensors: tuple[int, ...] | list[int] = SELECTED_SENSORS,
) -> dict[tuple[str, int], dict]:
    """Build selected PEMS04 sensor problems for the existing KANB runner."""
    raw = load_raw(base)
    return {
        ("PEMS04", int(sensor_id)): prepare_sensor(raw, int(sensor_id))
        for sensor_id in sensors
    }


if __name__ == "__main__":
    datasets = build_datasets()
    for key, prepared in datasets.items():
        counts = prepared["split"].value_counts().to_dict()
        metadata = prepared["metadata"]
        print(
            f"{key}: X={prepared['X'].shape}, Y={prepared['Y'].shape}, "
            f"splits={counts}, neighbours={metadata['neighbours']}"
        )
