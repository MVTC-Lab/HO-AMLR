# Numerical provenance and portability changes

The release removes local absolute paths and old dated-directory imports. It does not redesign the estimator. Original files are referenced relative to the source research repository in `SOURCE_PROVENANCE.json`; that manifest records the hash of the copied source, not a promise that a subsequently ported file has identical bytes.

| Portable file | Original source / retained content |
|---|---|
| `objectives.py` | `ho_amlr_dual_period_volare_20261124/models.py`, copied unchanged |
| `sparse_solver.py` | Same directory's `sparse_solver.py`; working-set implementation unchanged, local `sys.path` dependency replaced by installed OSQP |
| `compact_solver.py` | `ho_amlr_adaptive_scales_20261124/solver.py`, copied unchanged |
| `common.py` | Exact `read/write/sha/utc/npz/loss/transform/apply` functions from adaptive-scales `core.py`; portable root and fixed three-bin basis wrapper |
| `linear.py` | Exact `anchors` and `fit_block` functions from `ho_amlr_recent_failure_review_20261124/refit.py`; imports made package-relative |
| `ablation.py` | Exact `features`, `coordinates`, `checked_solve`, configuration map from `ho_amlr_quarterly_ablation_20261125/run.py` |
| `neural.py` | Exact architecture configuration, seeding, preprocessing, calibration masks, QLIKE and `run_fit` from `ho_amlr_neural_quarterly_20261125/experiment.py` |
| `external.py` | Exact `compute_block` from the manuscript's archived 2014 helper engine |
| `fixed_objective.py` | Exact `Objective` and `solve` from `ho_amlr_20261123/fit.py`; same two original log-forecast/QLIKE formulas, no unused model imports |
| `vendor/lstm.py` | Existing plain `model/LSTM.py`, unchanged |
| `vendor/itransformer/` | Existing pinned official integration, unchanged, including upstream license |

`data.py` reconstructs the original one-day feature, target and calendar definitions from provider inputs. Its arrays are checked against fingerprints independently generated from the original data adapters for all 52 main and 27 external cases, both before and after test inclusion. The BPQ schedule is metadata only: raw origin row, target date and original chronological split. It contains no RV values.

`experiments.py` provides portable chronological iteration, published-settings lookup, per-quarter checkpoints and output naming. `results.py` recomputes equal-stock aggregation and paired intervals. Result verification is separated from retraining so a table replay is never presented as a fresh model fit. Data-vintage mismatches and incomplete cohorts raise errors.

There is no automatic write back to the manuscript, no replacement of historical raw inputs, no external publishing, and no stored authentication material.
