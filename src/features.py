"""Feature engineering (Studio 6 / Report Chapter 8).

Leakage rule: every demand feature uses sales from at least 7 days earlier (lag >= 7).
So one model can forecast any of the next 7 days directly, and no feature needs information
that would not exist at prediction time.

Data-quality fixes applied before lags are computed:
  * likely-stockout days and Christmas closures are treated as unknown demand (NaN),
    so hidden demand does not drag lags/rolling means down (censored demand, MNAR).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_END = 1773   # train:      d_1000 .. d_1773
VAL_END = 1857     # validation: d_1774 .. d_1857 (84 days)
TEST_END = 1941    # test:       d_1858 .. d_1941 (84 days, untouched until the end)

CAT_FEATURES = ["store_id", "item_id", "state_id"]
NUM_FEATURES = ["lag_7", "lag_14", "lag_21", "lag_28", "rmean_7", "rmean_28", "rstd_28",
                "wday", "month", "is_event", "snap", "sell_price", "price_rel"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "sales"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "day_num"]).copy()
    clean = df["sales"].astype(float).where(~(df["likely_stockout"] | df["christmas"]))
    df["sales_clean"] = clean
    g = df.groupby("id")["sales_clean"]
    for lag in (7, 14, 21, 28):
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(7)
    df["rmean_7"] = shifted.groupby(df["id"]).transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["rmean_28"] = shifted.groupby(df["id"]).transform(lambda s: s.rolling(28, min_periods=10).mean())
    df["rstd_28"] = shifted.groupby(df["id"]).transform(lambda s: s.rolling(28, min_periods=10).std())
    # price relative to the series' own trailing 8-week median: catches promotions and odd price weeks
    pmed = df.groupby("id")["sell_price"].transform(lambda s: s.rolling(56, min_periods=7).median())
    df["price_rel"] = df["sell_price"] / pmed
    df["is_event"] = df["is_event"].astype(int)
    df["snap"] = df["snap"].astype(int)
    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")
    df["usable"] = ~(df["likely_stockout"] | df["christmas"]) & df["lag_28"].notna()
    return df


def split(df: pd.DataFrame):
    tr = df[(df["day_num"] <= TRAIN_END) & df["usable"]]
    va = df[(df["day_num"] > TRAIN_END) & (df["day_num"] <= VAL_END) & df["usable"]]
    te = df[(df["day_num"] > VAL_END) & (df["day_num"] <= TEST_END) & df["usable"]]
    return tr, va, te


def seasonal_naive(df: pd.DataFrame) -> np.ndarray:
    """Baseline: same weekday last week (lag_7); fall back to the 28-day mean."""
    return df["lag_7"].fillna(df["rmean_28"]).fillna(0).to_numpy()
