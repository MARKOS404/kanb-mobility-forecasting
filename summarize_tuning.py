#!/usr/bin/env python
"""Rank tuning configurations using validation data only.

Each input row is one (configuration, series, activation, seed) run. Scores are
first averaged across seeds within a series, then across series, so a series
with extra completed seeds cannot receive extra weight.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="results/tuning",
        help="Directory containing tuning CSV files (default: results/tuning)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Summary CSV path (default: <input_dir>/tuning_summary.csv)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output = Path(args.output) if args.output else input_dir / "tuning_summary.csv"

    files = sorted(
        path
        for path in input_dir.rglob("*.csv")
        if path.resolve() != output.resolve()
    )
    if not files:
        raise FileNotFoundError(f"No tuning CSV files found under {input_dir}")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["source_csv"] = str(path)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True, sort=False)

    required = {
        "experiment_id",
        "region",
        "grid_id",
        "activation",
        "seed",
        "val_relative_mae",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Tuning results are missing required columns: {missing}")

    if "status" in df.columns:
        df = df[df["status"].fillna("ok").eq("ok")].copy()
    df = df.dropna(subset=["val_relative_mae"])
    if df.empty:
        raise ValueError("No successful runs with a finite validation score were found")

    # Reject duplicate shards rather than silently counting a run twice.
    run_key = ["experiment_id", "region", "grid_id", "activation", "seed"]
    duplicated = df.duplicated(run_key, keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, run_key + ["source_csv"]].head(10)
        raise ValueError(
            "Duplicate tuning runs found. Use one row per configuration/grid/activation/seed.\n"
            + examples.to_string(index=False)
        )

    per_series = (
        df.groupby(["experiment_id", "activation", "region", "grid_id"], as_index=False)
        .agg(
            relative_mae=("val_relative_mae", "mean"),
            seed_sd=("val_relative_mae", "std"),
            n_seeds=("seed", "nunique"),
        )
    )

    summary = (
        per_series.groupby(["experiment_id", "activation"], as_index=False)
        .agg(
            score_mean=("relative_mae", "mean"),
            score_sd_across_series=("relative_mae", "std"),
            n_series=("grid_id", "size"),
            min_seeds=("n_seeds", "min"),
            max_seeds=("n_seeds", "max"),
        )
        .sort_values(["score_mean", "experiment_id", "activation"])
    )
    summary["rank"] = summary["score_mean"].rank(method="min").astype(int)
    summary = summary[
        [
            "rank",
            "experiment_id",
            "activation",
            "score_mean",
            "score_sd_across_series",
            "n_series",
            "min_seeds",
            "max_seeds",
        ]
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {len(summary)} ranked configurations -> {output}")


if __name__ == "__main__":
    main()
