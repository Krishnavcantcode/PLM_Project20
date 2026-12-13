"""Stage 1: build the model-ready dataset from the raw M5 files.

Lineage (every transformation from raw to model-ready):
  1. Read raw sales (wide: one column per day), calendar and weekly prices.
  2. Keep category FOODS_3 and the 20 best-selling items sold in all 10 stores (data minimisation).
  3. Keep days d_1000 .. d_1941 (Oct 2013 - May 2016), enough history for yearly patterns.
  4. Reshape wide -> long (one row per item-store-day).
  5. Join calendar (date, weekday, events, SNAP flags) and weekly sell price.
  6. Add `snap` = the SNAP flag of the row's own state.
  7. Flag likely stockouts (censored demand) and Christmas closures.
Output: data/processed/m5_subset.csv (+ data_version.json with row counts and a hash).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

CATEGORY_DEPT = "FOODS_3"
N_ITEMS = 20
FIRST_DAY = 1000
LAST_DAY = 1941
STOCKOUT_RUN = 7          # >= 7 zero days in a row ...
STOCKOUT_MIN_MEAN = 2.0   # ... for an item that normally sells >= 2 units/day


def load_raw():
    sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
    cal = pd.read_csv(RAW / "calendar.csv")
    if "d" not in cal.columns:  # mirror lacks the d column; row 1 = 2011-01-29 = d_1
        assert cal["date"].iloc[0] == "2011-01-29"
        cal["d"] = "d_" + (cal.index + 1).astype(str)
    prices = pd.read_csv(RAW / "sell_prices.csv")
    return sales, cal, prices


def select_series(sales: pd.DataFrame) -> pd.DataFrame:
    dept = sales[sales["dept_id"] == CATEGORY_DEPT]
    last_year = [f"d_{i}" for i in range(LAST_DAY - 364, LAST_DAY + 1)]
    totals = dept.groupby("item_id")[last_year].sum().sum(axis=1)
    stores_per_item = dept.groupby("item_id")["store_id"].nunique()
    eligible = totals[stores_per_item.reindex(totals.index) == 10]
    top_items = eligible.sort_values(ascending=False).head(N_ITEMS).index
    out = dept[dept["item_id"].isin(top_items)].copy()
    out.insert(0, "id", out["item_id"] + "_" + out["store_id"])  # mirror lacks the id column
    return out


def flag_stockouts(s: pd.Series) -> pd.Series:
    """Mark days inside a run of >= STOCKOUT_RUN zeros when the item normally sells well."""
    zero = (s == 0).astype(int)
    run_id = (zero.diff() != 0).cumsum()
    run_len = zero.groupby(run_id).transform("sum")
    prior_mean = s.shift(1).rolling(28, min_periods=14).mean()
    return (zero == 1) & (run_len >= STOCKOUT_RUN) & (prior_mean.groupby(run_id).transform("first") >= STOCKOUT_MIN_MEAN)


def build():
    sales, cal, prices = load_raw()
    raw_shapes = {"sales_rows": int(sales.shape[0]), "sales_day_columns": int(sales.shape[1] - 5),
                  "calendar_rows": int(cal.shape[0]), "price_rows": int(prices.shape[0])}

    sub = select_series(sales)
    day_cols = [f"d_{i}" for i in range(FIRST_DAY, LAST_DAY + 1)]
    long = sub.melt(id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
                    value_vars=day_cols, var_name="d", value_name="sales")
    long = long.merge(cal, on="d", how="left")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    long["snap"] = np.select(
        [long["state_id"] == "CA", long["state_id"] == "TX", long["state_id"] == "WI"],
        [long["snap_CA"], long["snap_TX"], long["snap_WI"]], 0)
    long["date"] = pd.to_datetime(long["date"])
    long["day_num"] = long["d"].str[2:].astype(int)
    long = long.sort_values(["id", "day_num"]).reset_index(drop=True)
    long["christmas"] = (long["date"].dt.month == 12) & (long["date"].dt.day == 25)
    long["likely_stockout"] = long.groupby("id", group_keys=False)["sales"].apply(flag_stockouts).astype(bool)
    long["is_event"] = long["event_name_1"].notna()

    keep = ["id", "item_id", "store_id", "state_id", "d", "day_num", "date", "wm_yr_wk", "weekday", "wday",
            "month", "year", "event_name_1", "event_type_1", "is_event", "snap", "sell_price", "sales",
            "christmas", "likely_stockout"]
    long = long[keep]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "m5_subset.csv"
    long.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    version = {"version": "v1.0", "file": "data/processed/m5_subset.csv", "sha256_16": digest,
               "rows": int(len(long)), "series": int(long["id"].nunique()), "items": int(long["item_id"].nunique()),
               "stores": sorted(long["store_id"].unique().tolist()), "first_date": str(long["date"].min().date()),
               "last_date": str(long["date"].max().date()), "selection": f"{CATEGORY_DEPT}, top {N_ITEMS} items by "
               f"last-365-day sales, sold in all 10 stores, days d_{FIRST_DAY}-d_{LAST_DAY}", "raw_shapes": raw_shapes}
    (OUT / "data_version.json").write_text(json.dumps(version, indent=2))
    print(json.dumps(version, indent=2))


if __name__ == "__main__":
    build()
