# Release validation

This report describes checks actually performed while assembling this release. The original manuscript and experiment folders were read as references; all new fits were written to separate scratch/output directories. They were not written back into the manuscript or historical runs.

## Data reconstruction

The portable adapters matched the original arrays for **52 main stock-period cases and 27 Risk Lab cases**, both with Test excluded and with Test included: **158 exact fingerprint checks**. The fingerprints cover the detailed histories, HAR design, targets, target dates, origin positions, chronological splits and available additional measures.

The dated BPQ public archive was downloaded through the portable command, its SHA-256 verified, and all 27 spreadsheets imported. An ordinary public Risk Lab download for MSFT was also imported and matched the archived evaluation arrays. VOLARE import was checked using the original authorized local exports; no credentials or exports are in this release.

## Actual retraining checks

| Experiment | What was rerun | Comparison with original snapshot |
|---|---|---|
| Main statistical models | All 52 cases, all Test quarters, both fitting windows; eight main statistical models plus Compact | 1,404 forecast series / 1,261,035 forecast values checked; maximum relative prediction difference 2.22×10⁻¹⁶ |
| Recent controlled ablations | All 25 VOLARE stocks, all 961 dates, Full and seven removals | 200 forecast series checked; maximum relative difference 2.22×10⁻¹⁶ |
| 2014 single-source experiment | All 27 stocks, four models, all 252 targets | 108 selected forecast series checked; maximum relative difference 2.22×10⁻¹⁶ |
| Fixed-Train and timing diagnostics | All 52 cases; fixed Train, single pretest refit, quarterly expanding | Maximum absolute per-stock QLIKE difference 5.32×10⁻⁹; maximum absolute native MSE difference 6.08×10⁻⁷ |
| Neural training | VOLARE MSFT, 2023Q1; LSTM and iTransformer, all five seeds | On RTX 3090 Ti, both models' forecasts matched exactly |

The tiny fixed-Train differences are within the original solver's numerical tolerance and do not change the displayed aggregate manuscript results. The current quarterly estimator and its preprocessing were preserved, rather than replacing the original fixed-Train interface in the timing control.

**The full 104 stock-model neural cohort was not retrained for this packaging task.** The neural check reran ten seed fits on the original GPU model, plus an alternate-device check. On RTX 3090, LSTM still matched exactly, while the largest iTransformer forecast relative difference was **1.6466%** for that pilot. The same pinned code, seeds and deterministic settings therefore do not establish cross-GPU bitwise equality. The full original five-seed daily loss panels are included, and their loss aggregation is checked independently.

## Numerical and result checks

Six automated tests passed:

- The profiled objective matches independently calculated final-RV QLIKE and its optimal intercept condition.
- The structured objective's gradient and Hessian-vector product agree with finite differences.
- Altering future feature values cannot change the fitted historical projection or scaling.
- QLIKE is invariant to a common positive unit multiplier.
- The block-bootstrap statistic equally weights stock-specific relative gains.
- The reference panels retain all expected stocks/models and average neural losses over seeds correctly.

The complete derived-loss verification command reproduced and checked the 20 main comparison rows, the eight recent controlled-ablation rows, the raw timing tables and the 2014 table. Paired intervals for the principal statistical references, all seven recent controlled removals and all three 2014 references were recomputed with 5,000 draws, seed 1123, and block lengths 10/20. The software also generated result figures and local forecast panels successfully.

Machine-readable retraining comparisons are in `VALIDATION.json`; the tested environment is in `ENVIRONMENT_TESTED.json`. The release is also checked from an isolated relocated copy, so the executable commands do not depend on the original dated research directories.

## Reproduction boundary

The code retrains final models using archived validation selections. The loss-panel path verifies reported evidence without raw observations; it is not a training rerun. A complete result-combiner integration check uses newly retrained statistical/external/diagnostic predictions together with original neural and historical-ablation prediction fixtures, and is not labeled as a fresh full-neural replication.

Exact training reproduction also depends on the source data vintage. A provider revision triggers an explicit fingerprint mismatch. Raw third-party data, account material, manuscripts and unrelated working code are excluded from the ZIP. The research remains retrospective: no release check establishes a prospective unseen-market evaluation.
