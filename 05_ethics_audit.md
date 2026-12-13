# Studio 5 — Data ethics audit and bias assessment

## Ethics checklist
| Question | Answer |
|---|---|
| Provenance known? | Yes — Walmart daily sales released for the M5 Forecasting competition (2020); copy taken from the public Nixtla GitHub mirror (Kaggle blocked on this network); file hash recorded |
| Consent / lawful basis | No personal data. Aggregated store sales released by the data owner for research use |
| Would people in the data be surprised? | No — no individuals are identifiable |
| Sensitive / protected attributes | None about people. **Proxy groups used for fairness:** state (CA/TX/WI) and SNAP benefit days (a proxy for low-income shoppers) |
| Data minimisation (GDPR Art. 5 spirit) | Only 20 items × 10 stores and the columns needed; no customer-level data requested |
| Disparate impact potential | Yes — a lean ordering policy could empty shelves on SNAP days or in one state |

## Bias sources
* **Sampling bias:** one retailer, three US states, best-selling food items only → results may not transfer to Indian kirana stores or slow movers.
* **Historical bias:** past stock-outs are baked into sales (a zero during an empty-shelf run is hidden demand, MNAR). Mitigation: 5.9% of rows flagged and excluded from training/evaluation; simulator estimates demand on those days.
* **Label bias:** low — sales are recorded by tills, not human annotators.

## Fairness metrics (Fairlearn MetricFrame, test window)
Equalised odds is defined for yes/no predictions; for a forecast we use its spirit — **equal error and equal service across groups**
(this adaptation is stated openly).

| Group | Forecast WAPE (model) | Forecast WAPE (baseline) | Fill rate (forecast-driven policy) |
|---|---|---|---|
| CA | 29.4% | 37.3% | 99.05% |
| TX | 26.6% | 33.6% | 99.36% |
| WI | 29.8% | 38.5% | 99.45% |
| Max difference across states | **3.2 pp** (baseline 4.9 pp) | | **0.40 pp** |
| SNAP day | 27.6% | 35.6% | 99.41% |
| Non-SNAP day | 29.0% | 36.8% | 99.18% |

**Policy for protected/proxy attributes:** state and SNAP flags are used only to *audit* fairness; the selected forecaster does not use
the SNAP flag as an input (dropped by the feature-selection rule) — we then verified SNAP days are not served worse.
