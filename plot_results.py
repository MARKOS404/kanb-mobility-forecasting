#!/usr/bin/env python
"""
plot_results.py — Phase C figures for the KANB forecasting thesis.

Reads results/kanb_forecasting_results.csv and writes figures/ :
  1. mae_by_horizon_<series>.png  - MAE vs horizon per activation (+persistence), one headroom series
  2. kanb_vs_baseline.png         - KANB vs baseline vs persistence, across all series (the RQ figure)
  3. learned_activations.png      - the curves KANB converged to (RQ3)
  4. persistence_periodicity.png  - persistence MAE vs horizon (the ~20-min dip)

Run:  python plot_results.py [path/to/results.csv]
Needs: pandas, numpy, matplotlib  (pip install matplotlib if missing)
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KANB = ["kanb17", "kanb18", "kanb21"]
BASE = ["relu", "gelu", "parametricgelu"]
ACTS = KANB + BASE
HZ   = [1, 2, 3, 4, 5, 6]
os.makedirs("figures", exist_ok=True)

csv = sys.argv[1] if len(sys.argv) > 1 else "results/kanb_forecasting_results_corrected.csv"
df = pd.read_csv(csv)
if "status" in df:
    df = df[df["status"].fillna("ok").eq("ok")].copy()
ACTS = [a for a in ACTS if a in set(df["activation"])]
df["mae_model_avg"] = df[[f"mae_t{h}_model" for h in HZ]].mean(axis=1)
df["mae_pers_avg"]  = df[[f"mae_t{h}_pers"  for h in HZ]].mean(axis=1)
df["group"] = df["activation"].map(lambda a: "KANB" if a in KANB else "baseline")
df["series"] = df["region"] + " " + df["grid_id"].astype(str)

# ---------- Fig 1: MAE by horizon for one headroom series ----------
pers_by_series = df.groupby("series")["mae_pers_avg"].first()
model_by_series = df.groupby("series")["mae_model_avg"].mean()
headroom = [s for s in pers_by_series.index if model_by_series[s] < pers_by_series[s]]
pick = headroom[0] if headroom else df["series"].iloc[0]

sub = df[df["series"] == pick]
fig, ax = plt.subplots(figsize=(7, 4.5))
for act in ACTS:
    s = sub[sub["activation"] == act]
    m = [s[f"mae_t{h}_model"].mean() for h in HZ]
    e = [s[f"mae_t{h}_model"].std()  for h in HZ]
    ax.errorbar(HZ, m, yerr=e, marker="o", capsize=3, label=act)
ax.plot(HZ, [sub[f"mae_t{h}_pers"].iloc[0] for h in HZ], "k--", lw=2, label="persistence")
ax.set(xlabel="horizon t+h (5-min steps)", ylabel="test MAE (vessels)",
       title=f"MAE by horizon — {pick}")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"figures/mae_by_horizon_{pick.replace(' ', '_')}.png", dpi=150); plt.close(fig)

# ---------- Fig 2: activation-specific seed distributions across all series ----------
order = sorted(df["series"].unique())
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(12, 5))
offsets = np.linspace(-0.25, 0.25, len(ACTS))
markers = ["o", "s", "^", "D", "v", "P"]
for offset, marker, act in zip(offsets, markers, ACTS):
    stats = (df[df.activation.eq(act)].groupby("series")["mae_model_avg"]
             .agg(["mean", "std"]).reindex(order))
    ax.errorbar(x + offset, stats["mean"], yerr=stats["std"], fmt=marker,
                ms=4, capsize=2, label=act)
ax.plot(x, pers_by_series.loc[order], "kx", ms=9, label="persistence")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
ax.set(ylabel="mean MAE over horizons (vessels)",
       title="Activation-specific mean and seed SD, per series")
ax.legend(ncol=2, fontsize=8); fig.tight_layout()
fig.savefig("figures/kanb_vs_baseline.png", dpi=150); plt.close(fig)

# ---------- Fig 3: the curves KANB learned (RQ3) ----------
xs = np.linspace(-6, 6, 400)
t = 1 / (1 + np.exp(-xs))
quad = lambda p: 2 * t * (1 - t) * p["yp1"] + t ** 2
cubic = lambda p: 3 * (1 - t) ** 2 * t * p["yp1"] + 3 * (1 - t) * t ** 2 * p["yp2"] + t ** 3
curves = {
    "kanb17": lambda p: p["a"] * quad(p),
    "kanb18": lambda p: cubic(p) + np.maximum(0, xs),
    "kanb21": lambda p: np.maximum(p["a"] * quad(p), p["b"] * xs),
}
records = []
for row in df[df.activation.isin(KANB)].itertuples():
    for block, params in enumerate(json.loads(row.final_params)):
        if params:
            records.append((row.activation, block, curves[row.activation](params)))
n_blocks = max((r[1] for r in records), default=-1) + 1
if n_blocks == 0:
    raise ValueError("No learned KANB parameters were found in final_params")
fig, axes = plt.subplots(1, n_blocks, figsize=(6 * n_blocks, 4.5), sharey=True)
axes = np.atleast_1d(axes)
colors = dict(kanb17="#0072B2", kanb18="#009E73", kanb21="#D55E00")
for block, ax in enumerate(axes):
    for act in KANB:
        ys = np.array([r[2] for r in records if r[0] == act and r[1] == block])
        if len(ys) == 0:
            continue
        for y in ys:
            ax.plot(xs, y, color=colors[act], alpha=.08, lw=.7)
        mean, sd = ys.mean(axis=0), ys.std(axis=0, ddof=1)
        ax.plot(xs, mean, color=colors[act], lw=2, label=act)
        ax.fill_between(xs, mean - sd, mean + sd, color=colors[act], alpha=.15)
    ax.plot(xs, np.maximum(0, xs), "k:", label="ReLU reference")
    ax.set(title=f"Transformer block {block + 1}", xlabel="input x")
axes[0].set_ylabel("activation(x)"); axes[-1].legend(fontsize=8)
fig.suptitle("Learned curves: individual runs and pointwise mean ± SD")
fig.tight_layout()
fig.savefig("figures/learned_activations.png", dpi=150); plt.close(fig)

# ---------- Fig 4: persistence periodicity (the ~20-min dip) ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
for s in order:
    ss = df[df["series"] == s]
    ax.plot(HZ, [ss[f"mae_t{h}_pers"].iloc[0] for h in HZ], marker="o", label=s)
ax.axvline(4, color="red", ls="--", lw=1, alpha=0.6, label="t+4 = 20 min")
ax.set(xlabel="horizon t+h (5-min steps)", ylabel="persistence MAE (vessels)",
       title="Persistence error by horizon (note the t+4 / 20-min dip)")
ax.legend(fontsize=7, ncol=2); fig.tight_layout()
fig.savefig("figures/persistence_periodicity.png", dpi=150); plt.close(fig)

# ---------- Fig 5: effect vs noise — the seeds spread wider than the activation gaps ----------
# For the biggest-headroom series, show each activation's 3 seeds (dots) + their mean (bar).
# The spread of one activation's dots rivals the gap between activations => the null, visualized.
from matplotlib.lines import Line2D
gap = (pers_by_series - model_by_series)
picks = list(gap.sort_values(ascending=False).index[:2])      # two biggest-headroom series
fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 4.2))
axes = np.atleast_1d(axes)
for ax, s in zip(axes, picks):
    sub = df[df["series"] == s]
    for i, act in enumerate(ACTS):
        vals = sub[sub["activation"] == act]["mae_model_avg"].values
        color = "#0072B2" if act in KANB else "#D55E00"
        jit = np.linspace(-0.12, 0.12, len(vals)) if len(vals) else np.array([])
        ax.scatter(i + jit, vals, s=45, color=color, alpha=0.85, zorder=3)
        if len(vals):
            ax.hlines(vals.mean(), i - 0.25, i + 0.25, color=color, lw=2.5, zorder=4)
    ax.set_xticks(range(len(ACTS)))
    ax.set_xticklabels(ACTS, rotation=30, ha="right", fontsize=8)
    ax.set_title(s, loc="left"); ax.set_ylabel("mean MAE over horizons (vessels)")
axes[0].legend(handles=[Line2D([0], [0], marker="o", ls="", color="#0072B2", label="KANB"),
                        Line2D([0], [0], marker="o", ls="", color="#D55E00", label="baseline")],
               frameon=False, fontsize=8)
fig.suptitle("Effect vs noise — 3 seeds (dots) + mean (bar) per activation", y=1.02)
fig.tight_layout()
fig.savefig("figures/effect_vs_noise.png", dpi=150, bbox_inches="tight"); plt.close(fig)

print("wrote 5 figures to figures/")
