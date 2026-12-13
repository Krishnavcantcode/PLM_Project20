# Studio 1 — Project statement (one page)

**Title (from the 30-project catalogue):** Project 20 — Optimizing Retail Inventory Replenishment Using Reinforcement Learning
**Team:** Krishnav Shende (2410807), solo (internship Aug–Nov 2026; project completed end to end afterwards)

**Problem.** A grocery store reorders each product every day. Too little stock → empty shelves and lost sales;
too much → cash tied up and spoiled food. Today many stores use a fixed reorder rule that ignores what demand
will do next week (weekends, SNAP benefit days, holidays).

**Approach.** Two stages. (1) Forecast daily demand per item-store with machine learning (LightGBM vs Ridge vs a
seasonal-naive baseline). (2) Decide order quantities with three policies in a simulator that replays real demand:
classic (s,S) rule, forecast-driven (s,S) rule, and a Q-learning agent. Deploy as an API with drift monitoring.

**Data source.** M5 Forecasting dataset (Walmart, 3 US states), public. Subset: 20 best-selling FOODS_3 items × 10 stores,
Oct 2013 – May 2016 (188,400 item-store-days).

**ML problem type.** Forecasting (regression on counts) + sequential decision making (reinforcement learning).

**Success definition (measurable).**
* Forecast WAPE on the untouched test window ≤ 0.9 × seasonal-naive WAPE.
* Total inventory cost lower than the classic rule while fill rate ≥ 95%.
* Fill-rate gap across states ≤ 2 percentage points; SNAP-day fill rate ≥ non-SNAP fill rate − 1 pp.

**Scope.** In: 200 item-store series, daily decisions, lead time 2 days, US$ costs as stated assumptions.
Out: supplier capacity, shelf-space limits, promotions planning, live store integration.

**Repository structure:** data / notebooks / src / tests / docs / reports (as required by Studio 1).
