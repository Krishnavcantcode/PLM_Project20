# Studio 3 — Feasibility report, CRISP-DM mapping, timeline

## Four-dimension feasibility matrix
| Dimension | Aspect | Project analysis | Risk | Mitigation |
|---|---|---|---|---|
| Technical | Data sufficiency n ≥ 10 × d | 130,417 training rows vs 14 features (needs ≥ 140) | Hidden stock-outs distort labels | Flag and exclude 5.9% likely-stockout days |
| Technical | Capability θ_achievable ≥ θ_required | Target WAPE ≤ 32.7%; achieved 28.5% | Unseen shocks (price, new competitor) | Drift monitor + retraining trigger |
| Technical | Latency ℓ ≤ ℓ_budget | Daily batch; API median 11 ms ≤ 500 ms budget | — | — |
| Economic | ΔV = N × (a_ML − a_base) × v | N = 200 series × 365 days = 73,000 decisions/yr; saving per decision = $3,693 / (200 × 84) = $0.22 → **ΔV ≈ $16,000 / yr** for this pilot | Costs are assumptions | Sensitivity noted in report |
| Economic | C_total = C_data + C_label + C_compute + C_eng + C_maint | Data $0 (public), labels $0 (sales are labels), compute ≈ $0 (laptop), engineering + maintenance are the real costs | Scaling to thousands of items | Same pipeline, batch jobs |
| Operational | Can it run for years? | Nightly batch job, API in Docker, manager keeps a manual override | Nobody responds to a 2 a.m. drift alert | Retraining trigger is automatic; alert goes to the analytics owner |
| Ethical (veto) | Harm to affected groups | No personal data; risk = empty shelves on SNAP days | Lean policy hurts low-income shoppers | Two ethical requirements, measured with Fairlearn and simulation |

**Decision: CONDITIONAL GO** — condition: the deployed policy must meet both ethical requirements. (Checked after evaluation: met.)

## CRISP-DM mapping
| Phase | What happened in this project | Riskiest? |
|---|---|---|
| 1 Business understanding | Cost vs service trade-off, SNAP fairness concern, success criteria | |
| 2 Data understanding | EDA: skewed sales, weekday + SNAP effects, Christmas closures, odd price weeks | |
| 3 Data preparation | Subset, reshape, joins, censored-demand flags, lag features with no leakage | **Yes** — zeros ≠ zero demand |
| 4 Modelling | Baseline, Ridge, LightGBM + Optuna; simulator + 3 policies incl. Q-learning | Yes — RL may not beat rules |
| 5 Evaluation | Test-window metrics, calibration, fairness, error analysis, cost/fill-rate comparison | |
| 6 Deployment | FastAPI + Pydantic, Dockerfile, drift monitor, CI quality gate | |
Loop-back that actually happened: modelling (high error on one item) → back to data understanding → found the $0.05 price
weeks of FOODS_3_234 and the hidden stock-outs.

**Framework choice:** CRISP-DM is the primary mapping (simple, the course's primary tool, fits a solo project). TDSP adds team
roles and a customer-acceptance stage, designed for enterprise teams. The Google ML life cycle's pipeline-vs-project split is used for
deployment: the nightly pipeline is automated; humans decide when to retrain and own accountability.

## Timeline (honest)
| Milestone | Planned (course) | Actual |
|---|---|---|
| Studios 1–3 (scoping) | Weeks 1–3 | Completed in the compressed solo sprint after the internship |
| Studios 4–6 (data, ethics, features) | Weeks 4–6 | Same sprint |
| Studios 7–9 (tracking, tuning, evaluation) | Weeks 7–9 | Same sprint |
| Studios 10–13 (API, drift, CI, responsible AI) | Weeks 10–13 | Same sprint; Docker build and DiCE not completed |
| Final presentation + portfolio | Week 15 | 14 Dec 2026 |
