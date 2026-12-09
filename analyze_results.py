#!/usr/bin/env python
"""Seed-aware analysis of the KANB forecasting experiment.

Reports activation-specific seed variation and paired, same-seed contrasts.
No pooled cross-series standard deviation is labelled as seed noise.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

KANB = ["kanb17", "kanb18", "kanb21"]
BASE = ["relu", "gelu", "parametricgelu"]
ACTS = KANB + BASE
HZ = range(1, 7)

csv = sys.argv[1] if len(sys.argv) > 1 else "results/kanb_forecasting_results_corrected.csv"
df = pd.read_csv(csv)
if "status" in df:
    df = df[df["status"].fillna("ok").eq("ok")].copy()
df = df[df.activation.isin(ACTS)].copy()
model_cols = [f"mae_t{h}_model" for h in HZ]
pers_cols = [f"mae_t{h}_pers" for h in HZ]
df["mae_model_avg"] = df[model_cols].mean(axis=1)
df["mae_pers_avg"] = df[pers_cols].mean(axis=1)
df["skill_persistence"] = 1 - df.mae_model_avg / df.mae_pers_avg

# Each SD below is across seeds for exactly one series and activation.
per_activation = (df.groupby(["region", "grid_id", "activation"])
    .agg(n_seeds=("seed", "nunique"), mae_mean=("mae_model_avg", "mean"),
         mae_sd=("mae_model_avg", "std"), skill_mean=("skill_persistence", "mean"),
         skill_sd=("skill_persistence", "std"), persistence=("mae_pers_avg", "first"))
    .reset_index())
best = per_activation.groupby(["region", "grid_id"])["mae_mean"].min()
pers = per_activation.groupby(["region", "grid_id"])["persistence"].first()
labels = np.where(best < pers, "has model headroom", "persistence-dominated / low-headroom")
series_class = pd.Series(labels, index=best.index, name="series_class")
per_activation = per_activation.merge(series_class.reset_index(), on=["region", "grid_id"])

# Direct activation comparisons, paired by series, horizon, and identical seed.
long = df.melt(id_vars=["region", "grid_id", "activation", "seed"],
               value_vars=model_cols, var_name="horizon", value_name="mae")
long["horizon"] = long.horizon.str.extract(r"t(\d+)").astype(int)
pairs = []
for k in KANB:
    for b in BASE:
        left = long[long.activation.eq(k)].rename(columns={"mae": "mae_kanb"})
        right = long[long.activation.eq(b)].rename(columns={"mae": "mae_baseline"})
        p = left.merge(right, on=["region", "grid_id", "seed", "horizon"], validate="one_to_one")
        p["kanb_activation"], p["baseline_activation"] = k, b
        p["paired_diff"] = p.mae_kanb - p.mae_baseline
        pairs.append(p[["region", "grid_id", "horizon", "seed", "kanb_activation",
                        "baseline_activation", "mae_kanb", "mae_baseline", "paired_diff"]])
paired = pd.concat(pairs, ignore_index=True)
paired_summary = (paired.groupby(["region", "grid_id", "horizon", "kanb_activation", "baseline_activation"])
    .paired_diff.agg(n="count", mean_diff="mean", sd_diff="std").reset_index())

Path("results").mkdir(exist_ok=True)
per_activation.to_csv("results/summary_per_activation.csv", index=False)
paired.to_csv("results/paired_same_seed_differences.csv", index=False)
paired_summary.to_csv("results/paired_same_seed_summary.csv", index=False)

print(f"Loaded {len(df)} successful runs from {csv}")
print("\nMean ± SD across seeds within each activation (all 10 series retained):")
shown = per_activation.copy()
shown["MAE mean ± SD"] = shown.apply(lambda r: f"{r.mae_mean:.4f} ± {r.mae_sd:.4f}", axis=1)
print(shown[["region", "grid_id", "series_class", "activation", "n_seeds", "MAE mean ± SD", "skill_mean"]].to_string(index=False))
print("\nPaired KANB-minus-baseline differences (negative favors KANB):")
headline = paired.groupby(["kanb_activation", "baseline_activation"]).paired_diff.agg(n="count", mean="mean", sd="std")
print(headline.round(4).to_string())
print("\nSaved activation-specific, paired per-grid/per-horizon, and skill-score tables in results/.")
