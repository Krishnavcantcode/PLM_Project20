"""CI quality gate (Studio 12): train a small model on a data subset and FAIL the build
if it does not beat the seasonal-naive baseline by at least 10% WAPE on the validation window."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CAT_FEATURES, FEATURES, TARGET, add_features, seasonal_naive, split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GATE = 0.90


def wape(y, p):
    return float(np.abs(np.asarray(y) - np.asarray(p)).sum() / np.asarray(y).sum())


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"])
    keep = sorted(df["id"].unique())[::4]                      # 50 of 200 series -> fast CI run
    df = add_features(df[df["id"].isin(keep)])
    tr, va, _ = split(df)
    m = lgb.train({"objective": "tweedie", "learning_rate": 0.05, "num_leaves": 31, "verbose": -1, "seed": 1},
                  lgb.Dataset(tr[FEATURES], tr[TARGET], categorical_feature=CAT_FEATURES), num_boost_round=300)
    w_model, w_base = wape(va[TARGET], m.predict(va[FEATURES])), wape(va[TARGET], seasonal_naive(va))
    ok = w_model <= GATE * w_base
    print(f"WAPE model={w_model:.4f} baseline={w_base:.4f} gate<={GATE * w_base:.4f} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
