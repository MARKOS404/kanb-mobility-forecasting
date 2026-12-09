# Upload preparation verification

Checked on 4 December 2026 against the prepared source copy.

- The saved final maritime CSV contains 300 successful runs.
- `analyze_results.py results/maritime/final_tuned_v1.csv` completed using the existing project environment and regenerated seed-aware, paired analysis tables under `results/`.
- Current PEMS04 source files match the source hashes in the supplied validation and final-test manifests.
- Python files compile, and notebook execution outputs are removed from the publication copies.

These checks do not retrain the models or reopen the PEMS04 final test partition. Raw PEMS04 data and processed maritime observations are not included. The historical maritime runner hash differs from the current development runner; the README and manifest distinguish the recorded historical experiment from the current code.
