# Experiment protocol and output map

## Forecast definition

The target is the next observed trading session's native realized variance, not volatility, an annualized standard deviation, or a multi-day mean. Inputs end at the forecast origin. The model does not pool coefficients across stocks or measurement sources.

The five detailed-history channels are log RV, the positive and negative parts of its change, and trailing means of log RV over 5 and 22 days. HAR regressors are the **logarithms of RV level averages**, not averages of log RV. This distinction is retained in the adapters. Histories contain 96 sessions; a channel-major flattening puts newest-to-oldest lags within each channel.

HAR is an OLS regression for log next-day RV. Training anchors use expanding prefix fits after 60 eligible labels; the warm prefix uses current-origin RV. Test-block anchors use OLS estimated inside that fitting window. Static multiplies HAR by the fitting-sample mean ratio `y / OOF_HAR`, the optimal constant QLIKE calibration in that interface.

HO-AMLR fits `HAR × exp(sy × (z beta + b))`, where `sy` is the fitting-sample standard deviation of log targets. The residual coordinates `z` are fitting-window OLS residuals of raw detailed-history columns on an intercept and standardized HAR design, then standardized using fitting-window moments. The main objective uses analytically profiled intercepts and smooth Group/Fused penalties (`epsilon=1e-4`) plus Ridge; the fixed historical diagnostic preserves its original unprofiled float64 Torch solver. No forecast clipping is applied to HO-AMLR.

The quarterly application blends the raw correction with same-window Static geometrically in forecast space. Alpha zero exactly returns Static. This is distinct from altering the coefficient penalty.

## Frozen choices and original selection rules

`configs/linear_penalties.json` stores the initially selected penalties and level-model prediction filters for every stock/period. These remain fixed at later quarterly refits. `configs/linear_selections.json` stores validation-selected fitting memory and alpha, including candidate validation scores. `configs/neural_hyperparameters.json` stores learning rates and seed-specific epoch budgets. `configs/neural_selections.json` stores neural fitting memory.

The original candidate grids are retained in `configs/search_spaces.json`. The HO grid has 18 combinations of Group, Fused and Ridge strengths. Sparse baselines use their own original lambda ratios and Elastic Net mixtures. Numerical ties within `1e-6` select stronger penalties at the initial grid stage; quarterly ties select smaller alpha and then expanding memory. No test-loss selection is added by this package.

The portable main training commands **condition on the archived validation selections**. They are sufficient to reproduce the reported final fits; they do not repeat the full original development campaign. Initial parameter searches are documented and frozen, not advertised as a newly independent model-selection experiment. The fixed HO diagnostic additionally replays its original warm-start grid path to the archived selected candidate because the finite-tolerance optimizer can depend on that path.

## Quarterly statistical forecasts

```bash
python -m ho_amlr.experiments linear
python -m ho_amlr.experiments linear --part validation
```

All nine statistical/compact models are fitted under both expanding and rolling-1000 windows. Each quarter's fit mask is the eligible samples with targets strictly earlier than its first forecast target. Fitting-window transformations and the HAR/Static references are recomputed in each block. The test aggregation applies each model's archived memory choice, plus HO/Compact alpha. HAR-RS and HARQ preserve their original selected nonpositive/author-range replacement rule and use training-only fallback quantities.

Output: `outputs/retrain/predictions/{BPQ|VOLARE}/{TICKER}_test.npz`, plus numerical checkpoints and convergence reports. Statistical checkpoints can be resumed; the file checksum, fit dates and forecast dates are checked first. A per-case contract rejects changed code/settings when reusing an output directory.

## Controlled ablations

```bash
python -m ho_amlr.experiments ablation --periods VOLARE
```

The paper's primary table is recent VOLARE only. Full plus seven removals are provided. Each removal holds the full model's selected memory, alpha and surviving penalty strengths fixed, then re-estimates its coefficients at every scheduled quarter. Removing asymmetry combines upward/downward changes into their signed difference. `NoScale` merges group penalties and removes the old fusion boundaries; `NoScaleGroupOnly` merges group penalties while retaining those boundaries. `NoFused` exactly reuses Full when Full's selected fusion strength is already zero.

Output: `outputs/retrain/ablation/{PERIOD}/{TICKER}_test.npz`. The default command also supports archived historical ablation context; only the VOLARE controlled table is the primary manuscript claim. Independently reselected-memory ablations are not substituted for the primary controlled evidence. Original auxiliary choices remain documented in `configs/ablation_selections.json`.

## Direct neural baselines

```bash
python -m ho_amlr.experiments neural --device cuda:0
```

LSTM and iTransformer use the same 96×5 observed history, without HAR anchors, HAR projection or Static shrinkage. Per-channel input moments use only the fitting-window histories. iTransformer additionally retains its official observed-window instance normalization. Architectures are the exact included source versions: width 32, LSTM one layer, iTransformer two encoder layers/four heads/feed-forward width 64, dropout 0.1.

The original two-stage protocol selected LR from `{0.001, 0.003}` and each seed's epoch budget using the first half of validation calendar quarters, with a 150-epoch cap, patience 15 and improvement threshold `1e-10`. Later validation quarters selected expanding versus rolling1000 memory. Those choices were frozen before test fitting and are included here.

Each quarterly refit restarts seeds 2021–2025. Training uses Adam, no weight decay, full batches, gradient norm clipping at 1, float32 networks and float64 final-RV QLIKE. The final forecasts from all five seeds are retained. Score each seed first, then average losses over seeds, dates and equally weighted stocks. Selecting the best seed or evaluating the mean prediction would change the experiment.

Output: `outputs/retrain/neural/{PERIOD}/{TICKER}/{MODEL}_test.npz`. Optional state dictionaries use `--save-models`. Cross-device dropout and floating-point differences can affect training even with deterministic algorithms; the validation report quantifies the hardware check.

## 2014 single-source evaluation

```bash
python -m ho_amlr.experiments external
python -m ho_amlr.experiments external --part validation
```

The four-model experiment uses Risk Lab alone. The original frozen source-specific penalties and memory/alpha choices are in `configs/external_selections.json`; its original research contract is in `configs/external_protocol.json`. No BPQ or VOLARE scale conversion is used. All 27 stocks must have the same 252 test sessions. This is historical frozen-procedure evidence with prior raw-data contact disclosed, not a prospective temporal confirmation.

Output: `outputs/retrain/predictions/RISKLAB2014/{TICKER}_test.npz`.

## Fixed-parameter and refit-timing diagnostics

```bash
# Requires requirements-neural.txt, including Torch for the old BPQ objective.
python -m ho_amlr.diagnostics --tickers MSFT
python -m ho_amlr.diagnostics
```

These commands retrain the original fixed-Train HO estimator, refit it once before Test, and generate quarterly-expanding raw HO forecasts. They use alpha one throughout the timing comparison. The historical fixed-Train version reconstructs its original train-fitted float32 feature interface, centered sklearn HAR prefix fits, and original float64 Torch optimization/warm-start path. The recent fixed-Train version preserves the original profiled solver and grid path. This distinction is necessary to reproduce the original fixed-parameter control rather than silently replacing it with a new training interface.

Output: `outputs/retrain/diagnostics/{PERIOD}/{TICKER}_test.npz`. The separate selected quarterly and 15-slope compact columns come from the main `linear` run. For a full reproduction, run diagnostics before combining newly trained results.

## Scoring and artifact map

```bash
python -m ho_amlr.results --reference --output outputs/reference_tables
python -m ho_amlr.results --from-runs outputs/retrain --output outputs/retrained_tables
```

| Manuscript evidence | Result file | Training command |
|---|---|---|
| Ten-model main comparison, including five-seed neural losses | `main_comparison.csv` (exclude `HO_Compact` for the ten-model table) | `linear` + `neural` |
| Per-stock main results | `stock_level.csv` | `linear` + `neural` |
| HO versus HAR/Static/sparse/neural references | `paired_intervals.csv` | Same predictions; paired block bootstrap |
| Recent controlled removals | `controlled_ablation.csv`, `ablation_intervals.csv` (VOLARE) | `ablation` |
| Selected 480-slope versus selected 15-slope model | `main_comparison.csv`, models HOAMLR / HO_Compact | `linear` |
| Fixed-Train 480-slope control and timing decomposition | `timing_diagnosis.csv` | `diagnostics` |
| 2014 additional-period evaluation | `external_2014.csv`, `external_intervals.csv` | `external` |

The archived timing panels also retain HAR/Static/Ordered-Lasso diagnostic context; fresh diagnostic training focuses on the HO contrasts shown in the manuscript timing table. Newly trained scoring requires complete cohorts and dates. Pilot outputs never pass this completeness requirement.

The bootstrap samples circular contiguous date blocks synchronously across stocks. It recomputes each stock's ratio of mean losses on each draw, then averages relative improvements across stocks. Defaults are 5,000 repetitions, seed 1123, block lengths 10 and 20, and marginal percentile 95% intervals. It does not resample model development or claim simultaneous coverage.

## Scope

This is the frozen one-day, 480-slope quarterly manuscript snapshot. Earlier unrelated index experiments, abandoned model variants, trading strategies, additional horizons and unpublished exploratory folders are not mixed into the release. The original manuscript and working research tree are not modified by these commands.
