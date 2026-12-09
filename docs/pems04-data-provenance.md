# PEMS04 raw dataset

This directory contains an unchanged research distribution of PEMS04 downloaded
from the ASTGNN repository on 2026-08-18.

## Files

- `PEMS04.npz`: NumPy archive with key `data` and shape `(16992, 307, 3)`.
  The axes are time step, sensor, and feature. The feature order used by the
  source implementation is traffic flow, occupancy, and speed.
- `PEMS04.csv`: directed graph edge list with columns `from`, `to`, and `cost`.

The archive contains 16,992 five-minute observations for 307 sensors. The
published dataset description places the observations between 2018-01-01 and
2018-02-28. The NPZ archive itself does not store timestamps or feature names;
those are reconstructed/documented in the accompanying notebook from the
source description.

## Provenance

- Dataset files:
  https://github.com/guoshnBJTU/ASTGNN/tree/main/data/PEMS04
- Original ASTGCN distribution:
  https://github.com/Davidham3/ASTGCN-2019-mxnet/tree/master/data/PEMS04
- Dataset description and benchmark context:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9861593/
- Original data system: Caltrans Performance Measurement System (PeMS).

No claim about a standalone dataset licence is made here. Check the upstream
repository and Caltrans PeMS terms before redistributing the raw files.

## Derived local artifacts

The raw files in this directory are not modified. The workspace root contains:

- `pems04_dataset_overview.ipynb`: exploratory analysis, leakage-safe sensor
  selection, nonlinear validation screen, and the initial KANB validation pilot.
- `pems04_pipeline.py`: reusable chronological feature/target construction and
  training-only input scaling for the frozen sensor set.
- `run_pems04_smoke.py`: resume-safe, validation-only KANB experiment runner.
- `results/pems04_smoke/`: experiment CSV files and hash-bearing manifests.

## Integrity

- `PEMS04.npz` SHA-256:
  `95A3C9B720FFFDB85F0330D09BFAB41B0B3CAD0CA86C0D7D5F3ACCACB4AC999A`
- `PEMS04.csv` SHA-256:
  `68FFAA80447EB34428A9999DC28363C61406EC0FD714686D0582D2386AC6F5F7`
