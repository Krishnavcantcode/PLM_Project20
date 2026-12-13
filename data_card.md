# Data card (datasheet) — M5 subset v1.0

* **Source:** M5 Forecasting competition data (Walmart; organised by the Makridakis Open Forecasting Center, 2020).
  Raw: 30,490 item-store series × 1,941 days of unit sales; calendar with events and SNAP days; 6,841,121 weekly price rows.
* **Copy used:** public mirror `github.com/Nixtla/m5-forecasts` (Kaggle not reachable from the build network).
* **Subset (data minimisation):** department FOODS_3, top 20 items by last-365-day sales that are sold in all 10 stores; days d_1000–d_1941
  (24 Oct 2013 – 22 May 2016) → 188,400 rows, 200 series.
* **Lineage:** raw wide sales → filter → melt to long → join calendar + prices → state SNAP flag → flags (Christmas, likely stock-out)
  → lag/rolling features (lag ≥ 7) → train/validation/test split by time.
* **Versioning:** `data/processed/data_version.json` holds row counts and a SHA-256 prefix; every MLflow run is tagged with it.
* **Known issues:** (1) hidden stock-outs: 5.94% of rows in zero-runs ≥ 7 days for items averaging ≥ 2/day (109 of 200 series);
  (2) Christmas closures: 600 rows with mean sales 0.05; (3) 49 anomalous price rows (< 50% of the item's median, e.g. FOODS_3_234 at $0.05);
  (4) IQR outliers 2.15% of rows — kept as genuine peaks (weekends, events).
* **No personal data.** Licence/terms: research use as published with the M5 competition.
