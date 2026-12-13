# Studio deliverables 1–13 → where the evidence is

| Studio | Deliverable (course) | Evidence in this repo |
|---|---|---|
| 1 | Project selection, one-page statement, repo structure | `docs/01_project_statement.md`, folder layout |
| 2 | Stakeholder map + requirements (≥ 2 ethical, measurable) | `docs/02_stakeholders_requirements.md` |
| 3 | Feasibility (4 dimensions, go/no-go), CRISP-DM, timeline | `docs/03_feasibility_crispdm_timeline.md` |
| 4 | Data acquisition + EDA, ≥ 3 quality issues + fixes | `src/data_prep.py`, `src/eda.py`, `reports/eda_summary.json`, `reports/figures/eda_*.png`, `docs/data_card.md` |
| 5 | Ethics audit + bias detection with Fairlearn | `docs/05_ethics_audit.md`, `reports/forecast_results.json → fairness_forecast` |
| 6 | Feature pipeline, filter + embedded selection, unit test | `src/features.py`, `reports/figures/feature_selection.png`, `tests/test_features.py` |
| 7 | MLflow experiment tracking | `mlflow.db` (open with `run_mlflow_ui.bat`) — baseline, ridge, default LightGBM, 25 Optuna trials, final test run |
| 8 | Hyperparameter optimisation with Optuna | `reports/figures/optuna_history.png`, `optuna_param_importance.png`, `forecast_results.json → optuna` |
| 9 | Comprehensive evaluation report | `reports/forecast_results.json`, `model_comparison.png`, `forecast_example.png` (calibration), error analysis |
| 10 | REST API (FastAPI + Pydantic) + Docker | `app/main.py`, `tests/test_api.py`, `Dockerfile` (written, not built) |
| 11 | Drift detection + monitoring + trigger policy | `src/drift.py`, `reports/drift_results.json`, `reports/evidently_drift_report.html`, `drift_psi.png` |
| 12 | CI/CD with GitHub Actions + quality gate | `.github/workflows/ci.yml`, `src/quality_gate.py` (PASS locally) |
| 13 | Responsible AI: risk tier, impact, SHAP, model card | `docs/model_card.md`, `shap_summary.png`, `shap_local.png`, `docs/05_ethics_audit.md` (DiCE not done) |
| RL core | Simulator + 3 policies + Q-learning | `src/inventory_sim.py`, `reports/inventory_results.json`, `policy_comparison.png`, `rl_learning_curve.png`, `fairness_fill_rate.png` |
