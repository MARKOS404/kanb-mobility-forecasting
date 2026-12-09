# KANB Mobility Forecasting

Research code and recorded experiment results for a bachelor thesis at the University of Piraeus. The study evaluates trainable KANB activation functions against ReLU, GELU, and ParametricGELU for short-term maritime and road traffic forecasting.

The implementation uses **TensorFlow/Keras**, with a feature-tokenized Transformer and six prediction horizons from 5 to 30 minutes.

## Read the work

- [Complete thesis in English](docs/mobility-forecasting-thesis.pdf)
- [Final maritime results brief in Greek](docs/maritime-results-brief-el.pdf)
- [Recorded maritime comparison: 300 runs](results/maritime/final_tuned_v1.csv)
- [Recorded PEMS04 final comparison: 150 runs](results/pems04_final/pems04_final_test_early_stopping_e150_seeds5.csv)

The report copies omit student identification and personal family information.

## Main finding

KANB is competitive in this setting, but the experiments do not establish consistent superiority over standard activations. KANB17 has the lowest maritime macro-average test relative MAE (0.8498), while ReLU ranks first on five of ten individual series. All nine maritime KANB-versus-baseline confidence intervals include zero.

On the selected PEMS04 sensors, KANB18 records relative MAE 0.747688 versus GELU at 0.750365. The reported aggregate improvement is 0.357%, with an exact sensor-level p-value of 0.0625 and a confidence interval including zero. The thesis gives the full protocol and interpretation.

## Architecture and evaluation

Each processed row is a vector of lag, count, and calendar features. A learned scalar projection creates feature tokens with feature-position embeddings. Two Transformer blocks apply non-causal self-attention across those tokens, followed by global average pooling and a six-output head. This is a feature-tokenized model rather than a conventional temporal-token Transformer.

The experiments use chronological 70/15/15 partitions, training-only scaling, validation-based model selection, persistence baselines, repeated seeds, and paired comparisons. Each maritime series is modeled separately.

## Repository layout

```text
run_experiments.py           Maritime experiment runner and activation definitions
kanb_activations.py          Additional activation implementations
pipeline.py                 Maritime dataset preparation
pems04_pipeline.py          PEMS04 feature and target preparation
run_pems04_*.py              Validation, tuning, and frozen-protocol final runners
analyze_results.py          Seed-aware and paired analysis of saved maritime CSVs
plot_results.py              Result and learned-activation plots
*.ipynb                     Working notebooks with execution outputs removed
results/maritime/            Final recorded maritime comparison
results/pems04_full/         Frozen validation evidence
results/pems04_final/        Final PEMS04 evidence
results/exploratory/         Earlier exploratory results, distinct from the final comparison
figures/                    Selected saved research plots
docs/                       Thesis, results brief, and dataset provenance
```

## Environment

Use Python 3.10 or 3.11 for the TensorFlow 2.15 environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The notebooks additionally need Jupyter. The requirements retain the NumPy 1.x compatibility constraint from the original project.

## Data

Raw observations and processed datasets are excluded. For PEMS04, see [dataset provenance and hashes](docs/pems04-data-provenance.md), obtain the upstream files, and place `PEMS04.npz` and `PEMS04.csv` under `data/PEMS04/`.

The maritime workflow expects ten processed Parquet files under `processed/Aegean/` and `processed/Brest/`. `data_pipeline.ipynb` and `PHASE_A_SUMMARY.md` document their construction. Obtain the underlying data separately before running training. Removing notebook outputs prevents accidental redistribution of displayed source observations; the recorded experiment CSVs retain aggregate model metrics.

## Inspect recorded results without retraining

```powershell
.\.venv\Scripts\python.exe analyze_results.py results/maritime/final_tuned_v1.csv
```

This computes per-activation seed variation and paired differences and writes derived analysis tables under `results/`. It does not train models or open the PEMS04 test partition.

## Development runs and final evaluation

The current maritime runner defaults to a validation-only development configuration. Its defaults differ from the final thesis protocol. Set configuration variables explicitly and use a new experiment identifier and output path for each changed protocol.

For example, after preparing maritime data:

```powershell
$env:EXPERIMENT_ID = 'local_smoke'
$env:EPOCHS = '2'
$env:SEEDS = '0'
$env:RUN_SCOPE = 'dev'
$env:EVALUATE_TEST = '0'
.\.venv\Scripts\python.exe run_experiments.py
```

The PEMS04 final runner deliberately requires frozen validation evidence, matching source/data hashes, and an explicit confirmation phrase. The Linux launch scripts also expect a local Singularity image and GPU setup. These protections are retained. The final training jobs were not rerun when preparing this repository.

## Provenance notes

PEMS04 source files retain their original bytes so their recorded source hashes can be checked. The maritime manifest has its absolute machine paths replaced with relative paths; numerical results and historical hashes are retained. Its historical runner hash differs from the current development runner, so it should not be interpreted as a fresh reproduction of that historical run.
