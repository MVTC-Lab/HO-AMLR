# Data sources and preparation

The repository distributes code, frozen metadata and **derived losses**. It does not redistribute provider archives, original observations, raw RV target arrays, authorized VOLARE account exports, credentials or signed download URLs. Source access and reuse follow the respective provider's terms.

## 1. Historical BPQ: 27 stocks

Source: Bollerslev–Patton–Quaedvlieg replication materials hosted by Andrew Patton at Duke University. Use the **20170703** archive:

<https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip>

Outer ZIP SHA-256:

```text
f3717cf109e263ff9ed362e51fe8113881db21e13cafd99e8cad435aadee4ca2
```

The nested `BPQ_replication_code_data/BPQ2016_Data.zip` has SHA-256 `a2e26e30a9b4957f8fbcab360d9dcce0dfeaecd194c0021cc5da393dc8f0f7f1`. Data come from `BPQ2016_Data/Data_5min/{TICKER}_RV_5min.xlsx`, sheet `1`.

The importer uses the original `RV`, `RQ`, `RVp`, `RVn` measures and original dates. It does not construct substitute semivariances, change variance units, or download current prices for historical tickers. The undated archive is a different vintage and must not be substituted.

```bash
python -m ho_amlr.data_access fetch-bpq
# Alternatively, use a locally obtained original archive:
python -m ho_amlr.data_access import-bpq --source /path/to/BPQ_replication_code_data_20170703.zip
```

The stock universe and raw-series-to-target schedules are frozen in `configs/universe.json` and `configs/schedules/BPQ_*.csv`. The original study used the intersection of the 27 source calendars (4,200 common sessions), plus valid causal histories. Some native calendars contain 4,202 rows; not every native row is a target in the common schedule. The schedule preserves those calendar exclusions rather than introducing additional observations in a replication.

| Partition | Target dates | Eligible targets per stock |
|---|---|---:|
| Train | 1997-10-07–2007-05-01 | 2,403 |
| Validation | 2007-05-02–2010-08-30 | 840 |
| Test | 2010-08-31–2013-12-31 | 840 |

## 2. Recent VOLARE: 25 stocks

Source: the **official VOLARE platform**, <https://volare.unime.it/>. Obtain an export through your own authorized access, retaining the original native daily observations for 2015-01-02–2026-10-30. No account or authentication bypass is provided.

Required fields are `date`, `symbol`, `rv5`, `rsp5`, `rsn5`, `rq5`. Some exports use `observation_date`; the importer accepts that alias. A directory with one file per ticker can omit `symbol` if each filename begins with `{TICKER}_`, e.g. `MSFT_VOLARE_daily.csv`. Include **INTC and PFE**, which were separate exports in the original snapshot. Combine authorized exports into one directory/CSV if needed.

```bash
python -m ho_amlr.data_access import-volare --source /path/to/authorized_exports
```

The command accepts a directory of CSV files, a CSV/CSV.GZ, or a ZIP containing CSV files. It checks all 25 frozen stocks and 2,975 unique raw dates per stock. Required measures retain their native units. Exact numeric array fingerprints are checked separately before training.

| Partition | Target dates | Targets per stock |
|---|---|---:|
| Train | 2015-06-22–2020-12-31 | 1,394 |
| Validation | 2021-01-04–2022-12-30 | 503 |
| Test | 2023-01-03–2026-10-30 | 961 |

The universe is the historical cohort excluding DD and UTX; the cohorts are not spliced into one series. Native source coverage and the fixed cohort are limitations of the study, not evidence of a survivorship-free market universe.

## 3. Chicago Booth Risk Lab: single-source 2014 evaluation

Source: Dacheng Xiu's **Risk Lab realized-volatility data**, <https://dachxiu.chicagobooth.edu/>. Respect the source's research-use conditions. The importer follows the public site's ordinary symbol and chart-data requests, preserving the original securities rather than whichever current security reuses a ticker. Explicit original PERMNO resolutions include DD 11703, UTX 17830, JPM 47896 and TRV 59459.

```bash
python -m ho_amlr.data_access fetch-risklab
# Optional one-stock access check:
python -m ho_amlr.data_access fetch-risklab --tickers MSFT
```

This experiment uses **published annualized 5-minute subsampled trade volatility squared** in native units. An unknown annualization divisor is not guessed. It does not splice, convert or calibrate Risk Lab into BPQ/VOLARE. No signed semivariance or quarticity measures are fabricated, so this evaluation has four models: HO-AMLR, HAR, Static and Ordered Lasso.

The fixed NYSE calendar is included in `configs/nyse_calendar.csv`. Missing, conflicting, nonpositive or unusable observations remain missing; no interpolation is performed. Only complete valid 96-day histories form a sample. Training ends 2007-05-01, validation spans 2007-05-02–2010-08-30, and realized 2010-08-31–2013-12-31 history is eligible only for scheduled later refits. Evaluation retains all **252 sessions, 2014-01-02–2014-12-31**, for every one of 27 stocks. The loader stops if that requirement fails.

For an independently obtained authorized extract, provide `data/raw/RISKLAB2014/{TICKER}.csv` with columns `date,rv5_trade_annual_vol,measurement_usable`; Boolean eligibility must follow the rules above. The downloader creates this format.

## Validate source vintage before fitting

```bash
python -m ho_amlr.verify_data
python -m ho_amlr.verify_data --periods BPQ --tickers MSFT --pretest
```

The archived fingerprints cover features, HAR design, targets, target positions, split labels, dates and available baseline measures. They were generated from the **original experiment arrays**, independently of the portable adapter. Checks are exact after canonical float64/integer/string serialization. They detect unit changes, altered source values and calendar mistakes.

Public providers can revise their files. If a fresh download differs, retain the new file as a different vintage and report the mismatch; do not alter hashes to make it pass. Exact reruns require the original authorized source vintage. The bundled derived-loss path remains runnable without that data access, but cannot replace a training replication.

## Prepared local directory

```text
data/raw/
  BPQ/{TICKER}.csv           date,rv5,rsp5,rsn5,rq5
  VOLARE/{TICKER}.csv        date,rv5,rsp5,rsn5,rq5
  RISKLAB2014/{TICKER}.csv   date,rv5_trade_annual_vol,measurement_usable
```

`--data-root /another/directory` is supported by import, verification and experiment commands. Downloaded data and all runtime outputs are ignored by Git. Keep your authorized copies outside public commits.
