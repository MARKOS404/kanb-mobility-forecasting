from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.getenv("FINAL_TRAINING_DIR", "results/followup/final_training"))
BASELINE = Path(
    os.getenv(
        "FINAL_TRAINING_BASELINE",
        "results/followup/kanb17/kanb17_depth2_constant_lr.csv",
    )
)
PARAM_DIR = ROOT / "param_history"


def read_successful(path):
    frame = pd.read_csv(path)
    if "status" in frame.columns:
        frame = frame[frame["status"].fillna("ok").eq("ok")]
    if frame.empty:
        raise ValueError(f"No successful rows in {path}")
    return frame


def summarize_results():
    candidate_paths = sorted(ROOT.glob("kanb17_depth2_*.csv"))
    if not candidate_paths:
        raise FileNotFoundError(f"No final-training result CSVs found under {ROOT}")

    frames = []
    if BASELINE.exists():
        baseline = read_successful(BASELINE).copy()
        baseline["comparison_label"] = "baseline_batch256_constant_lr"
        frames.append(baseline)
    else:
        baseline = None
        print(f"[warning] baseline not found: {BASELINE}")

    candidates = []
    for path in candidate_paths:
        frame = read_successful(path).copy()
        frame["comparison_label"] = frame["experiment_id"].astype(str)
        candidates.append(frame)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    summary = (
        combined.groupby(
            ["comparison_label", "batch", "lr_schedule"], dropna=False
        )["val_relative_mae"]
        .agg(runs="size", mean="mean", std="std", median="median", minimum="min")
        .reset_index()
        .sort_values("mean")
    )
    summary.to_csv(ROOT / "final_training_summary.csv", index=False)

    if baseline is not None:
        keys = ["region", "grid_id", "activation", "seed"]
        reference = baseline[keys + ["val_relative_mae"]].rename(
            columns={"val_relative_mae": "baseline_val_relative_mae"}
        )
        paired_frames = []
        for frame in candidates:
            paired = frame.merge(reference, on=keys, how="inner", validate="one_to_one")
            paired["candidate_val_relative_mae"] = paired["val_relative_mae"]
            paired["delta_vs_baseline"] = (
                paired["candidate_val_relative_mae"]
                - paired["baseline_val_relative_mae"]
            )
            paired["candidate_better"] = paired["delta_vs_baseline"] < 0
            paired_frames.append(
                paired[
                    keys
                    + [
                        "experiment_id",
                        "candidate_val_relative_mae",
                        "baseline_val_relative_mae",
                        "delta_vs_baseline",
                        "candidate_better",
                    ]
                ]
            )

        paired_rows = pd.concat(paired_frames, ignore_index=True)
        paired_rows.to_csv(ROOT / "final_training_paired_rows.csv", index=False)
        paired_summary = (
            paired_rows.groupby("experiment_id")
            .agg(
                pairs=("delta_vs_baseline", "size"),
                mean_delta=("delta_vs_baseline", "mean"),
                median_delta=("delta_vs_baseline", "median"),
                wins=("candidate_better", "sum"),
            )
            .reset_index()
        )
        paired_summary["win_rate"] = paired_summary["wins"] / paired_summary["pairs"]
        paired_summary.to_csv(ROOT / "final_training_paired_summary.csv", index=False)
    else:
        paired_summary = pd.DataFrame()

    restart_rows = []
    for frame in candidates:
        if "lr_restart_events" not in frame.columns:
            continue
        for row in frame.itertuples(index=False):
            events = json.loads(getattr(row, "lr_restart_events", "[]") or "[]")
            if not events:
                restart_rows.append(
                    {
                        "experiment_id": row.experiment_id,
                        "region": row.region,
                        "grid_id": row.grid_id,
                        "seed": row.seed,
                        "restart_occurred": False,
                        "restart_epoch": np.nan,
                        "learning_rate_before": np.nan,
                        "learning_rate_after": np.nan,
                        "val_loss_at_restart": np.nan,
                    }
                )
            for event in events:
                restart_rows.append(
                    {
                        "experiment_id": row.experiment_id,
                        "region": row.region,
                        "grid_id": row.grid_id,
                        "seed": row.seed,
                        "restart_occurred": True,
                        "restart_epoch": event["epoch"],
                        "learning_rate_before": event["learning_rate_before"],
                        "learning_rate_after": event["learning_rate_after"],
                        "val_loss_at_restart": event.get("val_loss"),
                    }
                )
    if restart_rows:
        pd.DataFrame(restart_rows).to_csv(ROOT / "warm_restart_events.csv", index=False)

    print("\nValidation relative-MAE summary (lower is better):")
    print(summary.to_string(index=False))
    if not paired_summary.empty:
        print("\nPaired comparison with depth-2/batch-256 constant-LR baseline:")
        print(paired_summary.to_string(index=False))


def summarize_parameter_steps():
    paths = sorted(PARAM_DIR.glob("kanb17_depth2_plateau_warm_restart__*.csv"))
    if not paths:
        print(f"[warning] no per-epoch warm-restart histories found under {PARAM_DIR}")
        return

    all_rows = []
    for path in paths:
        frame = pd.read_csv(path).sort_values(
            ["layer_index", "parameter_name", "epoch"]
        )
        group_columns = ["layer_index", "parameter_name"]
        for _, group in frame.groupby(group_columns, sort=False):
            group = group.copy().sort_values("epoch")
            group["parameter_delta"] = group["parameter_value"].diff()
            group["absolute_parameter_delta"] = group["parameter_delta"].abs()

            lr_transition = np.select(
                [
                    group["learning_rate"] < group["learning_rate"].shift(1),
                    group["learning_rate"] > group["learning_rate"].shift(1),
                ],
                ["reduction", "restart"],
                default="steady",
            )
            # An LR set at the end of epoch e is used while training epoch e+1.
            group["lr_event_before_epoch"] = pd.Series(
                lr_transition, index=group.index
            ).shift(1).fillna("initial")
            group["learning_rate_used"] = group["learning_rate"].shift(1)
            group["history_file"] = str(path)
            all_rows.append(group)

    steps = pd.concat(all_rows, ignore_index=True)
    steps.to_csv(ROOT / "parameter_step_changes.csv", index=False)
    step_summary = (
        steps.dropna(subset=["absolute_parameter_delta"])
        .groupby(
            [
                "experiment_id",
                "layer_index",
                "parameter_name",
                "lr_event_before_epoch",
            ]
        )["absolute_parameter_delta"]
        .agg(observations="size", mean_abs_change="mean", median_abs_change="median")
        .reset_index()
    )
    step_summary.to_csv(ROOT / "parameter_step_summary.csv", index=False)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    summarize_results()
    summarize_parameter_steps()
