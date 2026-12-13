"""Unit tests for the feature pipeline (Studio 6): shape, dtypes, and no leakage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FEATURES, add_features  # noqa: E402


def synthetic(n_days=60):
    rows = []
    for sid, store, state in [("A_CA_1", "CA_1", "CA"), ("B_TX_1", "TX_1", "TX")]:
        for d in range(1, n_days + 1):
            rows.append({"id": sid, "item_id": sid[0], "store_id": store, "state_id": state, "day_num": d,
                         "date": pd.Timestamp("2016-01-01") + pd.Timedelta(days=d), "wday": d % 7 + 1, "month": 1,
                         "is_event": False, "snap": 0, "sell_price": 2.0, "sales": d, "christmas": False,
                         "likely_stockout": False})
    return pd.DataFrame(rows)


def test_output_shape_and_dtypes():
    out = add_features(synthetic())
    assert len(out) == 120
    for f in FEATURES:
        assert f in out.columns
    assert all(np.issubdtype(out[f].dtype, np.number) for f in ["lag_7", "rmean_28", "price_rel"])


def test_no_leakage_lag7_uses_only_past():
    out = add_features(synthetic()).query("id == 'A_CA_1'").set_index("day_num")
    assert out.loc[30, "lag_7"] == 23          # sales on day 23
    assert np.isnan(out.loc[5, "lag_7"])       # no future/backfill
    assert out.loc[30, "rmean_7"] == np.mean(range(17, 24))  # days 17..23, never day 24+


def test_stockout_days_do_not_feed_lags():
    df = synthetic()
    df.loc[(df.id == "A_CA_1") & (df.day_num == 23), "likely_stockout"] = True
    out = add_features(df).query("id == 'A_CA_1'").set_index("day_num")
    assert np.isnan(out.loc[30, "lag_7"])
    assert not out.loc[23, "usable"]
