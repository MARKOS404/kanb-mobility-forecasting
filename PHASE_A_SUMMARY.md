# Phase A — Data Cleaning Summary (handoff to Phase B / model.ipynb)

Carries forward the decisions and gotchas from `data_pipeline.ipynb` so a new
session doesn't start cold. Code lives in `pipeline.py`; cleaned data in `processed/`.

## What this project is
Spatiotemporal **vessel-traffic forecasting**. Two regions: **Aegean** and **Brest**.
Each source CSV is one grid cell's **5-minute** time series of vessel counts, with
pre-built lag features (neighbor cells + the cell's own history) and calendar fields.
Goal: forecast vessel count per cell at **t+1 … t+6** (5–30 min ahead).

## Inputs / outputs
- **Source:** `data/Aegean/*_Model_Data.csv`, `data/Brest/Grid_*_Brest.csv`
  (the `Final_Dataset_bins.csv` files are the raw one-row-per-sighting source; ignore for modeling).
- **Cleaned output:** `processed/<region>/<grid_id>.parquet` — **10 files** (4 Aegean + 6 Brest).
  Each has a 5-min `DatetimeIndex` named `timestamp`, an `is_real` mask, counts, lags, calendar.

## Gotchas that are NOT obvious from the code
1. **Target column differs:** Aegean = `mmsi`, Brest = `Target_mmsi`.
   Calendar columns differ too (Aegean: `Week_Day/Month_Day/Hour`; Brest: `Year/Month/Day/Hour/Minute`).
2. **Aegean file `20017` had Excel serial-number timestamps** (e.g. `43405.02431`) mixed with
   text dates. Parse both, then `.dt.round("5min")` — the serials are a fraction of a second off
   the lattice, which silently dropped 7,673 rows on reindex until rounded.
3. **Per-grid schema:** every file has its *own* neighbor columns (absolute grid IDs), so
   concatenating grids creates massive **structural NaN**. We process **per grid** (Option A) and
   `dropna(axis=1, how="all")` to drop other grids' columns. Do NOT stack grids into one model
   without positional renaming of neighbors first.
4. **"Missing bin" means different things per region** (verified, not assumed):
   - **Aegean:** target is *never* 0 (min=1) → zero-traffic bins were dropped → a missing bin ≈ 0.
     Gaps filled with `0`. Only **7** gaps total; essentially complete.
   - **Brest:** ~30% of real rows are `0` (zero recorded *explicitly*) → a missing bin = **UNKNOWN**,
     not zero. So we **do not** fabricate zeros: short gaps `ffill(limit=3)` (=15 min), long gaps
     left `NaN` and flagged by `is_real`. ~22% gaps, and ~76% of the missing mass is long outages.
5. **Dropped 4 Brest grids** with >30% gaps: `76121` (79%), `73407` (56%), `75105` (50%), `76787` (32%).
   Kept the 6 dense Brest grids (<1% gaps) + all 4 Aegean.

## Modeling setup (Phase B) — already encoded in pipeline.py
- **Multi-horizon:** forward-shift the target to build `y_t+1 … y_t+6`.
- **Valid-row mask:** current row real & complete AND the future bin t+h is real (no target on a gap).
- **Current count is a feature** (known at t); **targets stay in raw counts** so MAE = vessels.
- **Temporal 70/15/15 split** (no shuffle, no overlap). **StandardScaler fit on TRAIN rows only**,
  manual `(x-mean)/std` so NaN survives.
- **Baseline = persistence** ("no change" = predict current count). A model must beat this.
- **Headroom warning:** quiet Brest grids have persistence MAE ~0.1–0.2 (almost no headroom).
  Real headroom is Aegean (2.5–3.8) and Brest `74769` (1.17). **Do not average MAE across grids.**

## How to resume in model.ipynb
```python
from pipeline import build_datasets, HORIZONS
datasets = build_datasets()            # {(region, grid_id): {X, Y, valid, split, y_now, scaler}}
```
Then: train a per-horizon model (start with sklearn `HistGradientBoostingRegressor` to confirm
signal vs persistence), evaluate per grid & horizon, then consider an LSTM (TF/Keras is in the venv,
and scaling is already set up).
