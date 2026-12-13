"""Nightly batch scoring (deployment pattern = batch).

Runs the trained models once over every item-store-day and writes the results to
data/processed/batch_scores.csv: the forecast, its 10th-90th percentile range and, for the
test window, the per-feature SHAP contributions (LightGBM's exact TreeSHAP, pred_contrib=True).
The API then serves these stored results, so the serving machine needs no ML library at all.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import VAL_END, add_features  # noqa: E402

META = json.loads((ROOT / "models" / "forecaster_meta.json").read_text())
FEATS = META["features"]
CATS = dict(zip(META["cat_features"], META["pandas_categorical"]))


def to_matrix(frame):
    cols = []
    for f in FEATS:
        if f in CATS:
            lookup = {c: i for i, c in enumerate(CATS[f])}
            cols.append(frame[f].astype(str).map(lookup).astype(float).to_numpy())
        else:
            cols.append(pd.to_numeric(frame[f], errors="coerce").astype(float).to_numpy())
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


def main():
    df = add_features(pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"]))
    X = to_matrix(df)
    models = {k: lgb.Booster(model_file=str(ROOT / "models" / f"{k}.txt")) for k in ("model", "q10", "q90")}
    out = df[["id", "day_num"]].copy()
    for k in ("model", "q10", "q90"):
        out["fc" if k == "model" else k] = np.clip(models[k].predict(X), 0, None).round(3)
    test = (df["day_num"] > VAL_END).to_numpy()
    contrib = models["model"].predict(X[test], pred_contrib=True)[:, :-1]
    for j, f in enumerate(FEATS):
        out[f"shap_{f}"] = np.nan
        out.loc[test, f"shap_{f}"] = contrib[:, j].round(4)
    out.to_csv(ROOT / "data" / "processed" / "batch_scores.csv", index=False)
    print("scored", len(out), "rows; SHAP for", int(test.sum()), "test-window rows")


if __name__ == "__main__":
    main()
