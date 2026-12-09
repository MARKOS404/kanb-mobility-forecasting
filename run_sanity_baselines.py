#!/usr/bin/env python
"""Ridge and histogram-gradient-boosting baselines on the corrected splits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from pipeline import build_datasets

def arrays(d, split):
    mask = d["split"].eq(split) & d["valid"].all(axis=1)
    return d["X"][mask].to_numpy("float32"), d["Y"][mask].to_numpy("float32")

def main(out="results/sanity_baselines.csv"):
    rows = []
    for (region, grid_id), d in build_datasets().items():
        xtr, ytr = arrays(d, "train"); xte, yte = arrays(d, "test")
        models = {"ridge": Ridge(alpha=1.0),
                  "hist_gradient_boosting": MultiOutputRegressor(
                      HistGradientBoostingRegressor(random_state=0))}
        for name, model in models.items():
            model.fit(xtr, ytr); pred = np.maximum(0, model.predict(xte))
            rec = {"region": region, "grid_id": grid_id, "baseline": name,
                   "n_train": len(xtr), "n_test": len(xte)}
            rec.update({f"mae_t{h}": float(v) for h, v in enumerate(
                np.abs(yte - pred).mean(axis=0), 1)})
            rows.append(rec)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {len(rows)} baseline results -> {out}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/sanity_baselines.csv")
