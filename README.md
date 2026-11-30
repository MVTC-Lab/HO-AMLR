# HO-AMLR: HAR-orthogonalized structured residual learning

Research code for **HO-AMLR: HAR-orthogonalized structured residual learning for next-day individual-stock volatility forecasting**, by Shuo Yang, Qiongyao Jiang, Liejun Wang, and Feng Yan.

[中文说明](README_CN.md) · [Data preparation](data/README.md) · [Experiment protocol](docs/EXPERIMENTS.md) · [Validation report](docs/VALIDATION.md)

## Introduction

Realized-volatility forecasts are an input to risk monitoring and asset allocation. Heterogeneous autoregressive (HAR) models represent persistence through daily, weekly and monthly summaries. A longer daily history can contain additional information, but it also introduces many overlapping, correlated predictors. Estimating their incremental contribution requires a clear reference forecast and explicit control of model complexity.

HO-AMLR studies this problem through a structured residual correction to HAR. It projects detailed historical features outside the fitting-sample HAR span, estimates a linear correction under final-variance QLIKE loss, and controls the correction using lag-group, within-group fused and ridge penalties. A quarterly application protocol rebuilds all fitted transformations using only previously realized labels. Validation selects fitting memory and the strength of the correction relative to a same-window calibrated HAR forecast (Static).

![HO-AMLR architecture](docs/architecture.png)

The implementation uses:

- **96 observed trading days and five channels:** log RV, positive and negative log-RV changes, and trailing 5-day and 22-day means of log RV.
- **480 slopes:** five channels × 96 lags, with lag zero denoting the newest observation. The deployed main model does not average these slopes into 15 coefficients.
- **HAR orthogonalization within each fitting window**, followed by fitting-window standardization. Nearly degenerate coordinates are disabled rather than amplified.
- **Three lag groups:** 0–4, 5–21 and 22–95. Fusion operates within each channel and lag group.
- **Quarterly refitting:** expanding or the latest 1,000 eligible observations; HO-AMLR additionally selects correction strength from {0, 0.25, 0.5, 1} on validation data.

The empirical evidence most clearly supports controlling group-level complexity. The recent controlled ablations provide weaker evidence for the incremental roles of orthogonalization and the particular three-group partition. The repository preserves those results and their uncertainty.

## Manuscript experiment snapshot

All stock-level losses are averaged equally across stocks. Neural results average **losses over five seeds**, not forecasts into an ensemble. Lower QLIKE and MSE are better.

| Sample | Stocks | Test period | HO-AMLR QLIKE | HO-AMLR MSE | Mean stock-specific QLIKE gain over HAR |
|---|---:|---|---:|---:|---:|
| BPQ | 27 | 2010-08-31–2013-12-31 | 0.136827 | 1.357119 | 2.690% |
| VOLARE | 25 | 2023-01-03–2026-10-30 | 0.199896 | 2.442586 × 10⁻⁷ | 9.807% |

The ten-model comparison includes **HO-AMLR, HAR, Static, HAR-RS, HARQ, LASSO, Elastic Net, Ordered Lasso, LSTM and iTransformer**. A separate 15-slope compact model is an additional structural comparison. The recent controlled removal of Group regularization raises QLIKE to **0.204557**.

A separate, four-model Risk Lab evaluation retains all 27 stocks and all 252 target sessions in 2014. HO-AMLR has mean QLIKE **0.144115**, compared with Static's **0.145727**; the mean stock-specific improvement is **1.127%**, with a paired 95% block-bootstrap interval of **[0.644%, 1.673%]**.

The main test periods were inspected during model development. The 2014 exercise applies a frozen procedure to another historical year and measurement source, with earlier raw-data contact disclosed. These are retrospective results; the 2014 exercise is not a prospective, never-viewed-data guarantee. Comparisons with Static and Ordered Lasso are smaller than comparisons with HAR, and several intervals include zero.

## What is included

```text
ho_amlr/             Portable data adapters, objectives, solvers, training and scoring
configs/             Published penalties, memory/alpha choices, neural settings, calendars
data/README.md       Sources, required fields, vintage checks and import commands
results/reference/   Derived daily losses and expected aggregate tables (no raw RV targets)
docs/                Method diagram, protocols, provenance and validation evidence
tests/               Numerical, causal-transform and result checks
scripts/             Convenience commands
```

There are two reproducibility paths:

1. **Result verification:** recompute tables, relative improvements and paired intervals from the bundled derived daily losses. This runs without provider data or a GPU. It does not retrain models.
2. **Model retraining:** obtain the original data from their providers, verify the reconstructed arrays, and refit models using the exact reported settings. Raw third-party data, account exports, passwords and tokens are not distributed here.

## Installation

Use **Python 3.10** and run commands from this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows users can activate the environment with `.venv\Scripts\activate`. The original numerical versions are pinned in the requirements. For direct LSTM and iTransformer retraining, additionally install:

```bash
python -m pip install -r requirements-neural.txt
```

The neural snapshot used PyTorch 2.12.0+cu130, float32 networks, float64 QLIKE, five fixed seeds, and RTX 3090 / RTX 3090 Ti GPUs. Install a PyTorch build suitable for your machine; CPU execution is supported but slower. Seed fixing does not guarantee identical GPU dropout streams or floating-point results across GPU models or software versions. The archived daily losses preserve the reported scores exactly. See [validation evidence](docs/VALIDATION.md) for the retraining checks actually performed.

## Quick start: verify the reported results

```bash
python -m unittest discover -s tests -v
python -m ho_amlr.verify_package
python -m ho_amlr.results --reference --output outputs/reference_tables
python -m ho_amlr.plot_results --output outputs/reference_figures
```

The scoring command recomputes daily-to-stock-to-sample aggregation, uses 5,000 synchronous circular date-block bootstrap draws (seed 1123; block lengths 10 and 20), and checks the main, controlled-ablation, timing and 2014 tables against the expected snapshot. It writes CSV tables and `VERIFIED.json`. It reports errors instead of silently accepting a different result. The figures command visualizes the archived losses and stock-specific improvements.

For a faster table-only run without intervals:

```bash
python -m ho_amlr.results --reference --no-bootstrap --output outputs/tables_only
```

## Obtain and check the data

See [data/README.md](data/README.md) for source attribution, required columns, the exact archive vintage and authorization requirements.

```bash
# Original dated BPQ replication archive; checksum verified before import.
python -m ho_amlr.data_access fetch-bpq

# Import your authorized official VOLARE CSV directory, CSV, or ZIP export.
python -m ho_amlr.data_access import-volare --source /path/to/volare_exports

# Public Risk Lab observations for the original securities, through 2014.
python -m ho_amlr.data_access fetch-risklab

# Fail if units, dates, source vintage or constructed features differ.
python -m ho_amlr.verify_data
```

Provider downloads can change. Exact training reproduction requires the archived data vintage: the verifier compares reconstructed feature, target and calendar arrays with hashes from the original experiment. An updated provider file is not silently treated as the same dataset. No cross-source calibration, annualization conversion or interpolation is applied. Risk Lab's published annualized volatility is squared in its native units.

## Retrain the experiments

Start with one stock and one quarter:

```bash
python -m ho_amlr.experiments linear --periods BPQ --tickers MSFT --quarter 2010Q3
python -m ho_amlr.experiments linear --periods VOLARE --tickers MSFT --quarter 2023Q1
python -m ho_amlr.experiments ablation --periods VOLARE --tickers MSFT --quarter 2023Q1
python -m ho_amlr.experiments external --tickers MSFT --quarter 2014Q1
python -m ho_amlr.experiments neural --periods VOLARE --tickers MSFT --quarter 2023Q1 --device cuda:0
```

Omit `--quarter` and `--tickers` for the complete frozen cohorts:

```bash
# Eight statistical comparison models plus the separate compact model, both periods.
python -m ho_amlr.experiments linear

# Full + seven controlled removals. The paper's primary ablation uses VOLARE.
python -m ho_amlr.experiments ablation

# Direct LSTM and iTransformer; all five seeds, fixed seed-specific epoch budgets.
python -m ho_amlr.experiments neural --device cuda:0

# Four-model, single-source 2014 evaluation.
python -m ho_amlr.experiments external

# Require all stocks, dates and models; combine the newly trained predictions.
python -m ho_amlr.results --from-runs outputs/retrain --output outputs/retrained_tables

# Observed RV / HO-AMLR forecast panels from your local outputs.
python -m ho_amlr.plot_forecasts --period BPQ
python -m ho_amlr.plot_forecasts --period VOLARE
```

Use `--device cpu` if a CUDA GPU is unavailable. All experiment commands accept `--data-root` and `--output`; choose an empty output directory after changing code, settings, device or inputs. Completed statistical/neural checkpoints can be resumed. `--save-models` also retains neural state dictionaries and requires additional disk space. Partial-quarter pilot files have separate names and cannot substitute for complete-run scoring.

The training entry points use the **reported validation-selected settings** in `configs/`. They reproduce fits conditional on those settings, rather than conducting a new model-development search. Original grids and selection rules are documented in [EXPERIMENTS.md](docs/EXPERIMENTS.md) and `configs/search_spaces.json`. `linear --part validation` and `external --part validation` replay quarterly validation forecasts with the archived penalties. The original fixed-Train timing diagnostic has a separate faithful retraining entry point described in that document.

## Evaluation details

QLIKE is computed stably as `expm1(log(y) - log(forecast)) - (log(y) - log(forecast))`. MSE uses native source units; only the displayed VOLARE MSE is multiplied by 10⁷. Reported improvements are `100 × mean_stock(1 − mean_loss_HO / mean_loss_reference)`, not a ratio of the two sample-wide mean losses.

Each quarterly fit uses only targets realized strictly before the first target in its forecast block. HAR coefficients, the HAR-reference projection, feature scaling, QLIKE calibration and residual coefficients are rebuilt in the same fitting window. Earlier realized test labels may enter later scheduled refits; test losses do not select the published penalties, memory or correction strength. Bootstrap intervals are conditional, marginal exploratory intervals for the frozen cohort and procedure.

## Citation and sources

A public manuscript link can be added when available. No DOI or acceptance status is asserted for this software release. Machine-readable author/title information is in [CITATION.cff](CITATION.cff).

- Corsi (2009), [A simple approximate long-memory model of realized volatility](https://doi.org/10.1093/jjfinec/nbp001).
- Bollerslev, Patton and Quaedvlieg, [original dated BPQ replication archive](https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip).
- [Official VOLARE platform](https://volare.unime.it/).
- Dacheng Xiu, [Chicago Booth Risk Lab realized volatility](https://dachxiu.chicagobooth.edu/).
- Liu et al. (2024), [iTransformer](https://openreview.net/forum?id=JePfAI8fah); vendored implementation pinned to commit `c2426e68ca13f74aaec08045c5c724d8ad328124`.

## License and acknowledgments

The source workspace's existing MIT license is preserved in [LICENSE](LICENSE). The iTransformer MIT notice and pinned upstream record are in [licenses/](licenses/). See [NOTICE](NOTICE) for source provenance and the scope of included artifacts. Software licenses do not grant rights to third-party datasets; provider terms govern data access and reuse.

The accompanying study acknowledges the Open Research Fund Program of Key Laboratory of Metallogenic Prediction of Nonferrous Metals and Geological Environment Monitoring (Ministry of Education), Central South University, project **2026YSJS06**.

To publish this project, extract the ZIP and upload the contents of `HO-AMLR/` to your repository. Keep `data/raw/`, `outputs/`, virtual environments and credentials out of commits; the supplied `.gitignore` excludes them. This package does not create or publish a GitHub repository automatically.
