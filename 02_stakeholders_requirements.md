# Studio 2 — Stakeholder map and requirements document

## Stakeholder map (interest, influence, conflict)
| Stakeholder | Type | Interest | Influence | Main concern / conflict |
|---|---|---|---|---|
| Store managers | Primary – model users | Fewer empty shelves, less manual ordering | Medium (adopt or override) | Must trust the advice → wants simple, explainable rules |
| Retail chain owner | Primary – business owner | Lower inventory cost, higher sales | High | Wants cost cuts fast (speed vs compliance) |
| Walmart / M5 organisers | Primary – data owner | Data used within its research licence | High (can withdraw data) | Provenance and permitted use |
| Data subjects | Primary ★ | — | — | **None at individual level**: sales are aggregated per item-store-day, no personal data |
| SNAP shoppers (low-income families) | Secondary – affected community | Food available on benefit days | Low | Lean stock policies could empty shelves exactly when they shop |
| Store staff | Secondary – affected | Predictable workload | Low | Many small deliveries = more unloading work |
| Regulators (consumer protection, food-waste rules) | Secondary | Fair treatment, less waste | Medium | Documentation, accountability |
| Auditors | Secondary | Reproducible decisions | Medium | Versioned data + models |
| Suppliers | **Adversarial** | Sell more units | Medium | Accurate ordering reduces over-ordering, i.e. their sales |

**Influence–interest matrix:** high influence/high interest → chain owner, data owner (manage closely); high interest/low
influence → store managers, SNAP shoppers (keep informed, protect); high influence/lower interest → regulators (keep satisfied);
low/low → staff, auditors (monitor).

**Built-in conflicts (Unit 1):** accuracy vs interpretability (LightGBM vs a rule managers trust → solved with SHAP reasons in
the API); cost cutting vs service (lean stock vs SNAP-day availability → fairness requirement below); speed vs compliance
(ship fast vs model card + documentation).

## Requirements with measurable acceptance criteria
| Type | Requirement | Acceptance criterion | Result |
|---|---|---|---|
| Functional | Forecast daily demand per item-store | API returns 7 daily forecasts + 80% range | Met |
| Functional | Recommend an order quantity with a reason | Integer ≥ 0 + explanation + policy name | Met |
| Non-functional | Beat the naive baseline | WAPE_model ≤ 0.9 × WAPE_naive on test (≤ 32.7%) | **Met: 28.5%** |
| Non-functional | Fast | API response ≤ 500 ms | **Met: median 11 ms** |
| Non-functional | Service level | Fill rate ≥ 95% | **Met: 99.3%** (forecast-driven) |
| Data | Enough history, fresh | ≥ 2 years daily history; data ≤ 1 day old at inference | Met (2.5 years) |
| Ethical 1 | No state served worse | max − min fill rate across CA/TX/WI ≤ 2 pp | **Met: 0.40 pp** |
| Ethical 2 | SNAP shoppers not under-served | fill rate(SNAP days) ≥ fill rate(non-SNAP) − 1 pp | **Met: +0.23 pp** |

Requirements are a living document (Unit 1): after EDA we added the censored-demand handling requirement
("stock-out days must not be used as zero demand").
