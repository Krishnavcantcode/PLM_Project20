# Project 20 — Optimizing Retail Inventory Replenishment Using Reinforcement Learning

**Course:** Project Life Cycle Management (BTECH CAP 501), B.Tech CS AI & ML, Sem 5, 2026-27
**Student:** Krishnav Shende (2410807) — solo project
**Repository:** https://github.com/Krishnavcantcode/PLM_Project20
**Data:** M5 (Walmart daily unit sales), 20 food items × 10 stores in California, Texas and Wisconsin

## The problem in one paragraph
Every day a store must decide how much to reorder. Order too little and shelves go empty (lost sales,
unhappy customers — on SNAP days these are often low-income families). Order too much and cash sits on
the shelf while food spoils. This project forecasts demand from real sales data, then compares three
ordering policies — a classic reorder rule, a forecast-driven rule, and a Q-learning agent — on cost,
service level and fairness.

## Headline results (untouched test window: 29 Feb – 22 May 2016)

| Forecaster | MAE (units/day) | RMSE | R² | WAPE |
|---|---|---|---|---|
| Seasonal naive (baseline) | 7.75 | 11.86 | 0.630 | 36.3% |
| Ridge regression | 6.39 | 9.68 | 0.754 | 29.9% |
| **LightGBM (Optuna-tuned)** | **6.08** | **9.30** | **0.772** | **28.5%** |

* Non-functional requirement "WAPE ≤ 0.9 × baseline" (≤ 32.7%): **met** (28.5%).
* 80% prediction interval covered **79.0%** of real sales → well calibrated.

| Ordering policy (200 series × 84 days) | Total cost | Fill rate | Stock-out days | Avg units on shelf |
|---|---|---|---|---|
| Classic (s,S) rule + EOQ | $33,685 | 98.2% | 2.6% | 69.8 |
| **Forecast-driven (s,S) + EOQ** | **$29,992 (−11.0%)** | **99.3%** | **1.2%** | 64.1 |
| Q-learning agent | $32,293 (−4.1%) | 96.4% | 6.5% | 53.7 |

**Finding:** the value comes from the forecast. The forecast-driven rule wins on cost *and* service.
The tabular Q-learning agent learnt a sensible reorder rule by itself and beat the classic rule on cost,
but did it by accepting more stock-outs — its 9-state view of the world is too coarse. Reported honestly
as required by the course format.

**Fairness (ethical requirements):** fill-rate gap across states ≤ 2 pp and SNAP-day fill rate ≥ non-SNAP − 1 pp
— **met by all three policies** (forecast-driven: 0.40 pp state gap, SNAP +0.23 pp).

## How to run
```
setup_windows.bat          (one time: installs packages)
run_demo.bat               (API + demo page at http://localhost:8000)
run_mlflow_ui.bat          (experiment dashboard at http://localhost:5000)
```
Rebuild everything from raw data (needs `data/raw/` with the M5 CSVs, see docs/data_card.md):
```
python src/data_prep.py        # raw -> model-ready subset + data version
python src/eda.py              # EDA figures + statistics
python src/train_forecast.py   # baseline, Ridge, LightGBM, Optuna, MLflow, evaluation, fairness, SHAP
python src/inventory_sim.py    # simulator, 3 policies, Q-learning
python src/drift.py            # PSI + Evidently drift report
python src/batch_score.py      # nightly batch: forecasts, ranges, SHAP -> batch_scores.csv (served by the API)
pytest -q tests                # unit tests
python src/quality_gate.py     # CI quality gate
```

## Repository map (one folder per course studio → see `studios/README.md`)
```
data/        raw (not committed, too large) | processed (model-ready subset + data_version.json)
src/         data_prep, eda, features, train_forecast, inventory_sim, drift, quality_gate
app/         FastAPI service + web UI (page.html)
tests/       unit tests (feature shape/dtype, leakage, API validation)
models/      LightGBM text models (model.txt, q10.txt, q90.txt), q_table.npy
reports/     results JSON, figures, Evidently HTML drift report
docs/        project statement, requirements, feasibility, stakeholders, ethics audit, model card, data card
studios/     index mapping Studios 1-13 to evidence
report/      final report (PDF + Word)
slides/      final presentation (PDF)
.github/     GitHub Actions CI workflow (tests + train + quality gate)
Dockerfile   container for the API
```

## What is done and what is not (course rule: label incomplete work)
| Item | Status |
|---|---|
| Data, EDA, ethics audit, feature pipeline, unit tests | Done, run |
| Baseline + 2 models, Optuna (25 trials), MLflow tracking | Done, run |
| Evaluation, calibration, fairness (Fairlearn), SHAP | Done, run |
| Simulator + 3 policies incl. Q-learning | Done, run |
| FastAPI + Pydantic validation + control-room web UI (live order advice + results) | Done, run on Windows laptop (tests pass) |
| Nightly batch scoring (text-format LightGBM models) | Done, run |
| Drift detection (PSI + Evidently) + retraining trigger | Done, run |
| GitHub Actions workflow | Done, runs on every push on GitHub (tests + quality gate pass) |
| Dockerfile | Written; **not built/run** |
| DiCE counterfactuals | **Not implemented** (replaced by a what-if: the API shows how stock level changes the order) |
| DVC | Not used; data versions tracked by hash in data_version.json and logged to MLflow |

AI assistance (Claude) was used for coding support; the design decisions, results and their interpretation
are explained in the report and the viva.
