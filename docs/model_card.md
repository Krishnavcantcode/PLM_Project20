# Model card — Project 20 demand forecaster + ordering policy

**Model:** LightGBM (Tweedie objective), Optuna-tuned (learning rate 0.0101, 158 leaves, 648 trees) + P10/P90 quantile models.
**Decision policy deployed:** forecast-driven (s,S) with EOQ batch size. Q-learning agent kept for comparison only.
**Intended use:** advise store managers on daily reorder quantities for fast-moving food items. Human keeps the final decision.
**Not intended for:** new products with < 28 days of history, non-food categories, promotion planning, any decision about people.

**Training data:** M5 Walmart sales, 20 FOODS_3 items × 10 stores, 21 Nov 2013 – 28 Feb 2016 (validation from 7 Dec 2015).
**Evaluation data:** untouched test window 29 Feb – 22 May 2016 (16,126 item-store-days).

**Performance (test):** MAE 6.08 units/day, RMSE 9.30, R² 0.772, WAPE 28.5% (baseline 36.3%). 80% interval coverage 79.0%.
**Performance by group:** WAPE CA 29.4%, TX 26.6%, WI 29.8%; SNAP days 27.6%, non-SNAP 29.0%.
**Business result (simulation):** −11.0% total cost vs classic rule, fill rate 99.3%.

**Explainability:** SHAP — top drivers are the 28-day and 7-day average demand, last week's same-day sales and the weekday.
**Limitations:** worst on FOODS_3_234 (odd $0.05 price weeks, WAPE > 100%); event days are harder (MAE 6.83 vs 6.01);
costs are assumptions; only 3 US states; demand on stock-out days is estimated.
**EU AI Act risk tier:** minimal risk (inventory optimisation is not in the high-risk list such as credit scoring, hiring or medical uses).
**Monitoring:** PSI on top features weekly; retrain if PSI > 0.25 on a top feature or 7-day MAE > 1.2 × 6.08.
**Owner / contact:** Krishnav Shende. Version 1.0 (data v1.0, hash in data/processed/data_version.json).
