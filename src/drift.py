"""Stage 5: monitoring and drift detection (Studio 11 / Report Chapter 13).

Reference data = the training window (what the model learnt from).
We compare three "current" windows against it:
  * a normal spring period (test window)            -> expect little drift
  * the Thanksgiving-Christmas holiday season 2015  -> expect drift
  * a simulated price shock (+25% prices)            -> expect strong drift on price features

PSI (Population Stability Index) for one feature:
    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)
    rule of thumb: < 0.10 stable | 0.10 - 0.25 watch | > 0.25 significant drift
Evidently AI produces the full HTML drift report.

Retraining trigger policy (written before deployment):
    RETRAIN if  PSI > 0.25 on any top-5 SHAP feature
            OR  rolling 7-day MAE > 1.2 x the test-window MAE (6.08 units)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import TRAIN_END, VAL_END, add_features  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
MONITORED = ["rmean_28", "rmean_7", "lag_7", "wday", "sell_price", "price_rel", "sales"]
NAVY, AMBER, RED = "#14284b", "#e0a526", "#d46a6a"


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    e, a = expected.dropna().to_numpy(float), actual.dropna().to_numpy(float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < bins // 2 + 1:  # many repeated values (e.g. price_rel = 1.0): use equal-width bins
        edges = np.histogram_bin_edges(e, bins=bins)
    edges[0], edges[-1] = -np.inf, np.inf
    ep = np.histogram(e, edges)[0] / len(e)
    ap = np.histogram(a, edges)[0] / len(a)
    ep, ap = np.clip(ep, 1e-4, None), np.clip(ap, 1e-4, None)
    return float(((ap - ep) * np.log(ap / ep)).sum())


def status(v):
    return "stable" if v < 0.10 else ("watch" if v <= 0.25 else "DRIFT")


def main():
    df = add_features(pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"]))
    df = df[df["usable"]]
    ref = df[df.day_num <= TRAIN_END]
    windows = {
        "Normal spring 2016 (test window)": df[df.day_num > VAL_END],
        "Holiday season 2015 (20 Nov - 31 Dec)": df[(df.date >= "2015-11-20") & (df.date <= "2015-12-31")],
    }
    shock = windows["Normal spring 2016 (test window)"].copy()
    shock["sell_price"] *= 1.25   # price_rel is relative to the trailing median, so it adapts by design
    windows["Simulated price shock (+25%)"] = shock
    # holiday window overlaps training dates, so compare it against the rest of the year instead
    ref_non_holiday = ref[~((ref.date.dt.month == 12) | ((ref.date.dt.month == 11) & (ref.date.dt.day >= 20)))]

    table = {}
    for name, cur in windows.items():
        base = ref_non_holiday if "Holiday" in name else ref
        table[name] = {f: round(psi(base[f], cur[f]), 3) for f in MONITORED}
    res = {"psi": table, "thresholds": {"stable": "<0.10", "watch": "0.10-0.25", "drift": ">0.25"},
           "status": {w: {f: status(v) for f, v in t.items()} for w, t in table.items()},
           "retrain_trigger": "PSI > 0.25 on any top-5 SHAP feature OR rolling 7-day MAE > 1.2 x 6.08"}
    res["retrain_decision"] = {w: any(t[f] > 0.25 for f in ["rmean_28", "rmean_7", "lag_7", "wday"]) or t["sell_price"] > 0.25
                               for w, t in table.items()}

    # Evidently AI report (normal vs reference)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        cols = MONITORED
        rep = Report([DataDriftPreset()])
        snap = rep.run(reference_data=ref[cols].sample(20000, random_state=1).reset_index(drop=True),
                       current_data=windows["Simulated price shock (+25%)"][cols].reset_index(drop=True))
        snap.save_html(str(ROOT / "reports" / "evidently_drift_report.html"))
        res["evidently"] = "reports/evidently_drift_report.html (reference = training window, current = price-shock window)"
    except Exception as e:  # noqa: BLE001
        res["evidently"] = f"not generated: {e}"

    (ROOT / "reports" / "drift_results.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(9, 3.4))
    t = pd.DataFrame(table)
    t.plot.bar(ax=ax, color=["#b8c4d8", AMBER, RED], rot=0)
    ax.axhline(0.10, color="grey", ls=":", lw=1); ax.axhline(0.25, color="black", ls="--", lw=1)
    ax.text(len(MONITORED) - 0.6, 0.26, "drift threshold 0.25", fontsize=8)
    ax.set_ylabel("PSI"); ax.set_title("Drift check: PSI per feature vs the training data"); ax.legend(fontsize=8)
    ax.set_yscale("symlog", linthresh=0.1)
    fig.tight_layout(); fig.savefig(FIG / "drift_psi.png"); plt.close(fig)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
