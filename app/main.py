"""Stage 6: deployment as a REST API (Studio 10 / Report Chapter 12).

Run:   uvicorn app.main:app --port 8000      then open http://localhost:8000

Endpoints
  GET  /                  demo page (pick a store + item + date, see the forecast and the order advice)
  GET  /health            liveness check
  GET  /forecast          7-day demand forecast with an 80% range, as of a chosen date
  POST /recommend-order   order advice from the forecast-driven (s, S) policy, with the reason why

Deployment pattern: batch in real life (one nightly run per store), exposed here as a real-time API
for the demo. "as_of_date" replays a past day so we can compare the forecast with what really sold.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Optional

import json

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import TRAIN_END, VAL_END, add_features  # noqa: E402

LEAD_TIME, PROTECT, Z = 2, 3, 1.65
HOLD_RATE, ORDER_COST = 0.01, 2.0
ACTIONS = np.array([0, 1, 2, 3, 4, 6])
RATIO_BINS = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])

# ---------- load once at start-up
# Deployment pattern = batch: src/batch_score.py runs the LightGBM models once (nightly in production)
# and stores forecasts, 10th-90th percentile ranges and SHAP contributions in batch_scores.csv.
# The API serves those stored results, so the serving machine needs no ML library.
META = json.loads((ROOT / "models" / "forecaster_meta.json").read_text())
FEATS = META["features"]
DF = add_features(pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"]))
SCORES = pd.read_csv(ROOT / "data" / "processed" / "batch_scores.csv")
DF = DF.merge(SCORES, on=["id", "day_num"], how="left")
STORES = sorted(DF["store_id"].astype(str).unique())
ITEMS = sorted(DF["item_id"].astype(str).unique())
_train = DF[(DF.day_num <= TRAIN_END) & DF.usable]
HIST_MEAN = _train.groupby("id")["sales"].mean()
_val = pd.read_csv(ROOT / "data" / "processed" / "forecasts_validation.csv")
RESID_SD = (_val["sales"] - _val["forecast"]).groupby(_val["id"]).std()
Q_TABLE = np.load(ROOT / "models" / "q_table.npy")
MIN_DATE = DF.loc[DF.day_num > VAL_END, "date"].min().date()
MAX_DATE = (DF["date"].max() - pd.Timedelta(days=6)).date()


def _show(v):
    """Feature value for display. Lags on stock-out days are blank on purpose (censored demand), LightGBM handles them."""
    if isinstance(v, str):
        return v
    f = float(v)
    return "blank (stock-out)" if np.isnan(f) else round(f, 2)


def shap_values(row: pd.DataFrame) -> np.ndarray:
    """SHAP values for one row (exact TreeSHAP from LightGBM, precomputed in the batch run)."""
    return row[[f"shap_{f}" for f in FEATS]].to_numpy(dtype=float)[0]


app = FastAPI(title="Project 20 - Retail Inventory Replenishment API",
              description="Demand forecast + order recommendation for 20 Walmart food items x 10 stores (M5 data).",
              version="1.0")


class OrderRequest(BaseModel):
    store_id: str = Field(..., examples=["CA_3"])
    item_id: str = Field(..., examples=["FOODS_3_090"])
    on_hand: int = Field(..., ge=0, le=100000, description="units on the shelf now")
    on_order: int = Field(0, ge=0, le=100000, description="units already ordered, not yet arrived")
    as_of_date: Optional[date] = Field(None, description=f"replay date between the test-window start and the last date")

    @field_validator("store_id")
    @classmethod
    def known_store(cls, v):
        if v not in STORES:
            raise ValueError(f"unknown store_id; choose one of {STORES}")
        return v

    @field_validator("item_id")
    @classmethod
    def known_item(cls, v):
        if v not in ITEMS:
            raise ValueError("unknown item_id; see GET /items")
        return v


def _window(store_id: str, item_id: str, as_of: Optional[date]) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of or MAX_DATE)
    if as_of.date() < MIN_DATE or as_of.date() > MAX_DATE:
        raise HTTPException(422, f"as_of_date must be between {MIN_DATE} and {MAX_DATE}")
    sid = f"{item_id}_{store_id}"
    w = DF[(DF["id"] == sid) & (DF["date"] >= as_of) & (DF["date"] < as_of + pd.Timedelta(days=7))]
    if len(w) < 7:
        raise HTTPException(404, "series/date not found")
    return w


@app.get("/health")
def health():
    return {"status": "ok", "model_features": len(FEATS), "series": DF["id"].nunique()}


@app.get("/items")
def items():
    return {"stores": STORES, "items": ITEMS, "replay_dates": [str(MIN_DATE), str(MAX_DATE)]}


@app.get("/forecast")
def forecast(store_id: str = Query(..., examples=["CA_3"]), item_id: str = Query(..., examples=["FOODS_3_090"]),
             as_of_date: Optional[date] = None):
    if store_id not in STORES or item_id not in ITEMS:
        raise HTTPException(422, "unknown store_id or item_id")
    w = _window(store_id, item_id, as_of_date)
    start = w["date"].iloc[0]
    h = DF[(DF["id"] == f"{item_id}_{store_id}") & (DF["date"] < start) & (DF["date"] >= start - pd.Timedelta(days=21))]
    return {"store_id": store_id, "item_id": item_id, "as_of_date": str(start.date()),
            "history": [{"date": str(r.date.date()), "actual_sales": int(r.sales)} for r in h.itertuples()],
            "days": [{"date": str(r.date.date()), "forecast": round(float(r.fc), 1), "low_10pct": round(float(r.q10), 1),
                      "high_90pct": round(float(r.q90), 1), "actual_sales": int(r.sales)} for r in w.itertuples()]}


@app.post("/recommend-order")
def recommend_order(req: OrderRequest):
    w = _window(req.store_id, req.item_id, req.as_of_date)
    sid = f"{req.item_id}_{req.store_id}"
    cover = float(w["fc"].iloc[:PROTECT].sum())
    sd = float(RESID_SD.get(sid, RESID_SD.median()))
    safety = Z * sd * np.sqrt(PROTECT)
    reorder_point = cover + safety
    price = float(w["sell_price"].iloc[0])
    eoq = float(np.sqrt(2 * ORDER_COST * HIST_MEAN.get(sid, cover / PROTECT) / (HOLD_RATE * price)))
    position = req.on_hand + req.on_order
    order = int(round(reorder_point + eoq - position)) if position <= reorder_point else 0
    ratio_state = int(np.digitize(position / max(cover, 1e-6), RATIO_BINS))
    rl_order = int(round(ACTIONS[Q_TABLE[ratio_state].argmax()] * cover / PROTECT))
    row = w.iloc[[0]]
    sv = shap_values(row)
    drivers = sorted(zip(FEATS, sv, row[FEATS].iloc[0].tolist()), key=lambda t: -abs(t[1]))[:4]
    reason = (f"Expected demand over the next {PROTECT} days (lead time {LEAD_TIME} + 1) is {cover:.0f} units; "
              f"adding a safety buffer of {safety:.0f} gives a reorder point of {reorder_point:.0f}. "
              f"Stock position is {position} units, so "
              + (f"we are at or below the reorder point: order up to {reorder_point:.0f} + {eoq:.0f} (EOQ batch) = {order} units."
                 if order else "we are above the reorder point: no order today."))
    return {"store_id": req.store_id, "item_id": req.item_id, "as_of_date": str(w["date"].iloc[0].date()),
            "recommended_order_units": order, "policy": "forecast-driven (s,S) with EOQ batch",
            "forecast_next_3_days": round(cover, 1), "safety_stock": round(safety, 1),
            "reorder_point": round(reorder_point, 1), "eoq_batch": round(eoq, 1), "stock_position": position,
            "q_learning_agent_would_order": rl_order, "reason": reason,
            "top_forecast_drivers_shap": [{"feature": f, "value": _show(v),
                                           "effect_on_log_demand": round(float(s), 3)} for f, s, v in drivers]}


def _load(name):
    f = ROOT / "reports" / name
    return json.loads(f.read_text()) if f.exists() else {}


@app.get("/results")
def results():
    """Headline project results for the dashboard tab (read from the evaluation outputs)."""
    fr, inv, dr = _load("forecast_results.json"), _load("inventory_results.json"), _load("drift_results.json")
    dv = json.loads((ROOT / "data" / "processed" / "data_version.json").read_text())
    fs = fr.get("feature_selection", {})
    return {"forecast_test": fr.get("test_comparison", {}), "calibration": fr.get("calibration", {}),
            "policies": inv.get("test", {}), "drift_psi": dr.get("psi", {}), "retrain": dr.get("retrain_decision", {}),
            "drift_status": dr.get("status", {}), "rows": fr.get("rows", {}), "windows": fr.get("windows", {}),
            "features_selected": fs.get("selected", []), "features_dropped": fs.get("dropped", []),
            "optuna": {k: fr.get("optuna", {}).get(k) for k in ("n_trials", "sampler", "best_val_MAE", "default_val_MAE")},
            "nfr1": fr.get("requirement_nfr1", {}), "shap_mean_abs": fr.get("shap_mean_abs", {}),
            "rl_curve": inv.get("rl_training_cost_curve", []), "q_policy": inv.get("q_table", {}),
            "assumptions": inv.get("assumptions", {}),
            "data_version": {k: dv.get(k) for k in ("version", "sha256_16", "rows", "series", "items", "first_date", "last_date")}}


PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
