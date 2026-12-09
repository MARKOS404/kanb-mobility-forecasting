"""Shared data-prep for the vessel-traffic forecasting project.

Phase A (cleaning) ran in data_pipeline.ipynb and saved one Parquet per grid
under processed/<region>/<grid_id>.parquet -- each with a 5-min DatetimeIndex
named "timestamp", an `is_real` mask (True = real observation, False = inserted
gap), plus count / lag / calendar columns.

Import this module from model.ipynb (Phase B) to rebuild the model-ready
datasets WITHOUT re-running the whole cleaning pipeline:

    from pipeline import build_datasets, HORIZONS
    datasets = build_datasets()          # {(region, grid_id): prepared dict}

See PHASE_A_SUMMARY.md for the decisions and gotchas behind this code.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HORIZONS = range(1, 7)                       # forecast t+1 .. t+6  (5-30 min ahead)
REGION_TARGET = {"Aegean": "mmsi", "Brest": "Target_mmsi"}   # target col differs per region


def load_grids(region, base="processed"):
    """Reload the cleaned per-grid frames saved in Phase A -> {grid_id: DataFrame}."""
    out = {}
    for f in sorted(Path(base, region).glob("*.parquet")):
        out[int(f.stem)] = pd.read_parquet(f)
    return out


def make_supervised(g, target, horizons=HORIZONS):
    """Multi-horizon targets via forward-shift of `target`.

    y_t+h is valid only if (a) the current row is a real, complete observation
    AND (b) the future bin t+h is also real -- so no target lands on a gap.
    The current count stays IN X as a feature (it is known at time t).
    """
    real = g["is_real"]
    feat_cols = [c for c in g.columns if c not in {"grid_id", "source", "is_real"}]
    X = g[feat_cols]
    feat_ok = real & X.notna().all(axis=1)

    Y, valid = {}, {}
    for h in horizons:
        Y[h] = g[target].shift(-h)
        fut_real = real.shift(-h, fill_value=False)
        valid[h] = feat_ok & fut_real
    Y = pd.DataFrame({f"y_t+{h}": Y[h] for h in horizons})
    valid = pd.DataFrame({f"ok_t+{h}": valid[h] for h in horizons})
    return X, Y, valid


def prepare_grid(g, target, horizons=HORIZONS, train_frac=0.70, val_frac=0.15):
    """make_supervised + temporal 70/15/15 split + train-only StandardScaler.

    Targets stay in RAW counts (MAE is interpretable in vessels). Scaling uses a
    manual (x - mean) / std so NaN passes through untouched (Brest keeps its
    long-gap NaNs, which the `valid` masks exclude from train/eval anyway).
    """
    X, Y, valid = make_supervised(g, target, horizons)

    n = len(g)
    cut1 = g.index[int(n * train_frac)]
    cut2 = g.index[int(n * (train_frac + val_frac))]
    split = pd.Series("train", index=g.index)
    split[g.index >= cut1] = "val"
    split[g.index >= cut2] = "test"

    # A sample is usable only when both its input row and its target row belong
    # to the same chronological split.  Without this guard, the final h rows of
    # train/validation could borrow labels from the following split.
    for h in horizons:
        target_split = split.shift(-h)
        valid[f"ok_t+{h}"] &= target_split.eq(split)

    fit_rows = (split == "train") & g["is_real"] & X.notna().all(axis=1)
    scaler = StandardScaler().fit(X[fit_rows])
    Xs = (X - scaler.mean_) / scaler.scale_           # NaN-safe transform

    return {"X": Xs, "Y": Y, "valid": valid, "split": split,
            "y_now": g[target], "scaler": scaler}     # y_now = raw current count (baseline)


def build_datasets(base="processed"):
    """Load every kept grid and prepare it -> {(region, grid_id): prepared dict}."""
    datasets = {}
    for region, target in REGION_TARGET.items():
        for gid, g in load_grids(region, base).items():
            datasets[(region, gid)] = prepare_grid(g, target)
    return datasets
