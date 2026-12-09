from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:  # The TensorFlow container may omit plotting extras.
    plt = None


ROOT = Path(os.getenv("KANB17_FOLLOWUP_DIR", "results/followup/kanb17"))
PARAM_DIR = ROOT / "param_history"


def load_results():
    files = sorted(ROOT.glob("kanb17_depth*.csv"))
    if not files:
        raise FileNotFoundError(f"No KANB17 result CSVs found under {ROOT}")
    frames = [pd.read_csv(path).assign(source_file=path.name) for path in files]
    results = pd.concat(frames, ignore_index=True)
    if "status" in results:
        results = results[results["status"].fillna("ok").eq("ok")].copy()
    results["val_relative_mae"] = pd.to_numeric(results["val_relative_mae"], errors="coerce")
    results["depth"] = pd.to_numeric(results["depth"], errors="coerce").astype("Int64")
    return results.dropna(subset=["val_relative_mae", "depth"])


def summarize_results(results):
    group_columns = ["experiment_id", "depth", "lr_schedule"]
    summary = (
        results.groupby(group_columns, dropna=False)["val_relative_mae"]
        .agg(runs="count", mean="mean", std="std", median="median", minimum="min", maximum="max")
        .reset_index()
        .sort_values(["mean", "depth"])
    )
    summary["standard_error"] = summary["std"] / np.sqrt(summary["runs"])
    summary.to_csv(ROOT / "validation_summary.csv", index=False)
    print("\nValidation summary (lower relative MAE is better):")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    if plt is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for schedule, group in summary.groupby("lr_schedule"):
            group = group.sort_values("depth")
            ax.errorbar(
                group["depth"].astype(int),
                group["mean"],
                yerr=group["standard_error"],
                marker="o",
                capsize=4,
                label=schedule,
            )
        ax.set_xlabel("Transformer depth")
        ax.set_ylabel("Mean validation relative MAE")
        ax.set_title("KANB17: depth and learning-rate schedule")
        ax.set_xticks(sorted(summary["depth"].astype(int).unique()))
        ax.grid(alpha=0.25)
        ax.legend(title="LR schedule")
        fig.tight_layout()
        fig.savefig(ROOT / "validation_depth_schedule.png", dpi=180)
        plt.close(fig)
    return summary


def load_parameter_history():
    files = sorted(PARAM_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No parameter-history CSVs found under {PARAM_DIR}")
    history = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    for column in ("depth", "layer_index", "epoch", "parameter_value"):
        history[column] = pd.to_numeric(history[column], errors="coerce")
    return history.dropna(subset=["depth", "layer_index", "epoch", "parameter_value"])


def summarize_parameter_history(history):
    group_columns = [
        "experiment_id",
        "depth",
        "lr_schedule",
        "layer_index",
        "epoch",
        "parameter_name",
    ]
    summary = (
        history.groupby(group_columns, dropna=False)["parameter_value"]
        .agg(runs="count", mean="mean", std="std", minimum="min", maximum="max")
        .reset_index()
        .sort_values(["depth", "parameter_name", "lr_schedule", "layer_index", "epoch"])
    )
    summary.to_csv(ROOT / "parameter_trajectory_summary.csv", index=False)

    if plt is not None:
        for depth in sorted(summary["depth"].astype(int).unique()):
            selected = summary[summary["depth"].eq(depth)]
            parameters = sorted(selected["parameter_name"].unique())
            fig, axes = plt.subplots(len(parameters), 1, figsize=(9, 3.8 * len(parameters)), squeeze=False)
            for axis, parameter in zip(axes[:, 0], parameters):
                param_rows = selected[selected["parameter_name"].eq(parameter)]
                for (schedule, layer_index), group in param_rows.groupby(["lr_schedule", "layer_index"]):
                    group = group.sort_values("epoch")
                    label = f"{schedule}, layer {int(layer_index) + 1}"
                    axis.plot(group["epoch"], group["mean"], marker="o", label=label)
                    spread = group["std"].fillna(0.0)
                    axis.fill_between(
                        group["epoch"].to_numpy(dtype=float),
                        (group["mean"] - spread).to_numpy(dtype=float),
                        (group["mean"] + spread).to_numpy(dtype=float),
                        alpha=0.10,
                    )
                axis.set_title(f"KANB17 parameter {parameter} — depth {depth}")
                axis.set_xlabel("Completed epochs")
                axis.set_ylabel(parameter)
                axis.grid(alpha=0.25)
                axis.legend(fontsize=8, ncol=2)
            fig.tight_layout()
            fig.savefig(ROOT / f"parameter_trajectories_depth_{depth}.png", dpi=180)
            plt.close(fig)
    return summary


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    results = load_results()
    summarize_results(results)
    history = load_parameter_history()
    summarize_parameter_history(history)
    if plt is None:
        print("matplotlib is not installed; CSV summaries were created, but plots were skipped.")
    print(f"\nSaved summaries and plots under {ROOT.resolve()}")


if __name__ == "__main__":
    main()
