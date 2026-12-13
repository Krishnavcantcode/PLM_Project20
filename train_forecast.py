"""Stage 3: demand forecaster (Studios 6-9 / Report Chapters 8-11, 14).

  * baseline (seasonal naive) vs Ridge regression vs LightGBM
  * feature selection: filter (mutual information) + embedded (LightGBM gain importance)
  * Optuna hyperparameter search on the validation window, every run tracked in MLflow
  * final model refit on train+validation, judged once on the untouched test window
  * prediction intervals (10th-90th percentile) and their calibration (coverage)
  * fairness by state and by SNAP day with Fairlearn MetricFrame
  * SHAP explanations
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (CAT_FEATURES, FEATURES, NUM_FEATURES, TARGET, add_features,  # noqa: E402
                      seasonal_naive, split)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
NAVY, AMBER, GREY = "#14284b", "#e0a526", "#b8c4d8"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
SEED = 42
N_TRIALS = 25


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    ss_res, ss_tot = (err ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - ss_res / ss_tot), "WAPE": float(np.abs(err).sum() / y.sum())}


def mae(y, p):
    return float(np.abs(np.asarray(y) - np.asarray(p)).mean())


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / y.sum())


def ridge_pipeline(features):
    num = [f for f in features if f in NUM_FEATURES]
    cat = [f for f in features if f in CAT_FEATURES]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("prep", pre), ("model", Ridge(alpha=1.0))])


def lgb_params(extra=None):
    p = {"objective": "tweedie", "tweedie_variance_power": 1.2, "learning_rate": 0.05, "num_leaves": 63,
         "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 1.0, "verbose": -1, "seed": SEED, "num_threads": 2}
    if extra:
        p.update(extra)
    return p


def fit_lgb(params, Xtr, ytr, Xva=None, yva=None, rounds=1500):
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=[c for c in CAT_FEATURES if c in Xtr.columns])
    if Xva is None:
        return lgb.train(params, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def main():
    t0 = time.time()
    raw = pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"])
    version = json.loads((ROOT / "data" / "processed" / "data_version.json").read_text())
    df = add_features(raw)
    tr, va, te = split(df)
    res = {"rows": {"train": len(tr), "validation": len(va), "test": len(te)},
           "windows": {"train": f"{tr.date.min().date()} to {tr.date.max().date()}",
                       "validation": f"{va.date.min().date()} to {va.date.max().date()}",
                       "test": f"{te.date.min().date()} to {te.date.max().date()}"}}

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("project20_demand_forecast")
    tags = {"data_version": version["version"], "data_sha256_16": version["sha256_16"]}

    # ---------- feature selection: filter (MI) + embedded (LightGBM importance)
    samp = tr.sample(30000, random_state=SEED)
    Xmi = samp[FEATURES].copy()
    for c in CAT_FEATURES:
        Xmi[c] = Xmi[c].cat.codes
    Xmi = Xmi.fillna(Xmi.median(numeric_only=True))
    mi = pd.Series(mutual_info_regression(Xmi, samp[TARGET], discrete_features=[f in CAT_FEATURES + ["wday", "month", "is_event", "snap"] for f in FEATURES], random_state=SEED), index=FEATURES).sort_values(ascending=False)
    m0 = fit_lgb(lgb_params(), tr[FEATURES], tr[TARGET], va[FEATURES], va[TARGET])
    imp = pd.Series(m0.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    # Decision rule: drop a feature only if it is in the bottom 3 of BOTH rankings.
    bottom_mi, bottom_imp = set(mi.index[-3:]), set(imp.index[-3:])
    dropped = sorted(bottom_mi & bottom_imp)
    selected = [f for f in FEATURES if f not in dropped]
    res["feature_selection"] = {"mutual_information": mi.round(4).to_dict(), "lgb_gain_share": imp.round(4).to_dict(),
                                "rule": "drop if bottom-3 in both MI and LightGBM gain", "dropped": dropped,
                                "selected": selected}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    mi.sort_values().plot.barh(ax=axes[0], color=NAVY); axes[0].set_title("Filter: mutual information")
    imp.sort_values().plot.barh(ax=axes[1], color=AMBER); axes[1].set_title("Embedded: LightGBM gain share")
    fig.tight_layout(); fig.savefig(FIG / "feature_selection.png"); plt.close(fig)

    # ---------- validation comparison: baseline vs ridge vs default LightGBM
    comp = {}
    comp["Seasonal naive (baseline)"] = metrics(va[TARGET], seasonal_naive(va))
    with mlflow.start_run(run_name="baseline_seasonal_naive", tags=tags):
        mlflow.log_param("model", "seasonal_naive_lag7")
        mlflow.log_metrics({f"val_{k}": v for k, v in comp["Seasonal naive (baseline)"].items()})
    ridge = ridge_pipeline(selected).fit(tr[selected], tr[TARGET])
    comp["Ridge regression"] = metrics(va[TARGET], np.clip(ridge.predict(va[selected]), 0, None))
    with mlflow.start_run(run_name="ridge", tags=tags):
        mlflow.log_params({"model": "ridge", "alpha": 1.0, "n_features": len(selected)})
        mlflow.log_metrics({f"val_{k}": v for k, v in comp["Ridge regression"].items()})
    m1 = fit_lgb(lgb_params(), tr[selected], tr[TARGET], va[selected], va[TARGET])
    comp["LightGBM (default)"] = metrics(va[TARGET], m1.predict(va[selected], num_iteration=m1.best_iteration))
    with mlflow.start_run(run_name="lgbm_default", tags=tags):
        mlflow.log_params({**{k: v for k, v in lgb_params().items() if k != "verbose"}, "best_iteration": m1.best_iteration})
        mlflow.log_metrics({f"val_{k}": v for k, v in comp["LightGBM (default)"].items()})

    # ---------- Optuna
    def objective(trial):
        extra = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                 "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
                 "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
                 "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
                 "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.05, 1.6)}
        t = time.time()
        m = fit_lgb(lgb_params(extra), tr[selected], tr[TARGET], va[selected], va[TARGET])
        score = mae(va[TARGET], m.predict(va[selected], num_iteration=m.best_iteration))
        trial.set_user_attr("best_iteration", m.best_iteration)
        with mlflow.start_run(run_name=f"optuna_trial_{trial.number:02d}", nested=True, tags=tags):
            mlflow.log_params({**extra, "best_iteration": m.best_iteration})
            mlflow.log_metrics({"val_MAE": score, "fit_seconds": time.time() - t})
        return score

    t_opt = time.time()
    with mlflow.start_run(run_name="optuna_study", tags=tags):
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=N_TRIALS)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_MAE", study.best_value)
    opt_seconds = time.time() - t_opt
    best = study.best_params
    best_iter = study.best_trial.user_attrs["best_iteration"]
    m_best = fit_lgb(lgb_params(best), tr[selected], tr[TARGET], va[selected], va[TARGET])
    va_pred = m_best.predict(va[selected], num_iteration=m_best.best_iteration)
    comp["LightGBM (Optuna-tuned)"] = metrics(va[TARGET], va_pred)
    res["validation_comparison"] = comp
    res["optuna"] = {"n_trials": N_TRIALS, "sampler": "TPE (Bayesian)", "objective": "validation MAE",
                     "best_params": best, "best_iteration": best_iter, "best_val_MAE": study.best_value,
                     "default_val_MAE": comp["LightGBM (default)"]["MAE"], "search_seconds": round(opt_seconds, 1),
                     "search_space": {"learning_rate": "0.01-0.2 (log)", "num_leaves": "15-255 (log)",
                                      "min_child_samples": "10-300 (log)", "feature_fraction": "0.5-1.0",
                                      "lambda_l2": "0.001-30 (log)", "tweedie_variance_power": "1.05-1.6"}}
    hist = study.trials_dataframe()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.scatter(hist["number"], hist["value"], color=GREY, s=18, label="trial")
    ax.plot(hist["number"], hist["value"].cummin(), color=NAVY, lw=2, label="best so far")
    ax.axhline(comp["LightGBM (default)"]["MAE"], color=AMBER, ls="--", label="default LightGBM")
    ax.set_xlabel("trial"); ax.set_ylabel("validation MAE"); ax.set_title("Optuna optimisation history"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "optuna_history.png"); plt.close(fig)
    try:
        pimp = optuna.importance.get_param_importances(study)
        res["optuna"]["param_importance"] = {k: round(v, 3) for k, v in pimp.items()}
        fig, ax = plt.subplots(figsize=(6, 3))
        pd.Series(pimp).sort_values().plot.barh(ax=ax, color=NAVY); ax.set_title("Hyperparameter importance")
        fig.tight_layout(); fig.savefig(FIG / "optuna_param_importance.png"); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        res["optuna"]["param_importance_error"] = str(e)

    # validation-window forecasts from the train-only model (used to TRAIN the RL agent, no test leakage)
    q_extra = {k: v for k, v in best.items() if k != "tweedie_variance_power"}
    va_out = va[["id", "store_id", "item_id", "state_id", "day_num", "date", "snap", "sell_price", TARGET]].copy()
    va_out["forecast"] = va_pred
    res_sd = float(np.std(va[TARGET].to_numpy() - va_pred))

    # ---------- final model: refit on train + validation, evaluate ONCE on test
    trva = pd.concat([tr, va])
    final = fit_lgb(lgb_params(best), trva[selected], trva[TARGET], rounds=best_iter)
    te_pred = final.predict(te[selected])
    q10 = fit_lgb(lgb_params({**q_extra, "objective": "quantile", "alpha": 0.1}), trva[selected], trva[TARGET], rounds=best_iter)
    q90 = fit_lgb(lgb_params({**q_extra, "objective": "quantile", "alpha": 0.9}), trva[selected], trva[TARGET], rounds=best_iter)
    lo, hi = np.clip(q10.predict(te[selected]), 0, None), np.clip(q90.predict(te[selected]), 0, None)
    ridge_f = ridge_pipeline(selected).fit(trva[selected], trva[TARGET])
    test_comp = {"Seasonal naive (baseline)": metrics(te[TARGET], seasonal_naive(te)),
                 "Ridge regression": metrics(te[TARGET], np.clip(ridge_f.predict(te[selected]), 0, None)),
                 "LightGBM (Optuna-tuned)": metrics(te[TARGET], te_pred)}
    res["test_comparison"] = test_comp
    base_w = test_comp["Seasonal naive (baseline)"]["WAPE"]
    res["requirement_nfr1"] = {"criterion": "WAPE_model <= 0.9 x WAPE_baseline on test",
                               "WAPE_model": test_comp["LightGBM (Optuna-tuned)"]["WAPE"], "WAPE_baseline": base_w,
                               "threshold": 0.9 * base_w,
                               "met": bool(test_comp["LightGBM (Optuna-tuned)"]["WAPE"] <= 0.9 * base_w)}
    y = te[TARGET].to_numpy()
    inside = (y >= lo) & (y <= hi)
    res["calibration"] = {"interval": "10th-90th percentile (nominal 80%)", "coverage_test": float(inside.mean()),
                          "coverage_by_state": {s: float(inside[te["state_id"].to_numpy() == s].mean()) for s in ["CA", "TX", "WI"]},
                          "coverage_snap_day": float(inside[te["snap"].to_numpy() == 1].mean()),
                          "coverage_non_snap_day": float(inside[te["snap"].to_numpy() == 0].mean())}
    with mlflow.start_run(run_name="final_lgbm_test", tags=tags):
        mlflow.log_params({**best, "rounds": best_iter, "trained_on": "train+validation", "features": ",".join(selected)})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_comp["LightGBM (Optuna-tuned)"].items()})
        mlflow.log_metric("test_interval_coverage", res["calibration"]["coverage_test"])

    # ---------- fairness (Fairlearn MetricFrame): forecast error per group
    def mf(sens, pred):
        frame = MetricFrame(metrics={"MAE": mae, "WAPE": wape}, y_true=te[TARGET].to_numpy(), y_pred=pred,
                            sensitive_features=sens)
        return {"by_group": frame.by_group.round(4).to_dict(), "difference": frame.difference().round(4).to_dict()}
    res["fairness_forecast"] = {
        "state_model": mf(te["state_id"].astype(str).to_numpy(), te_pred),
        "state_baseline": mf(te["state_id"].astype(str).to_numpy(), seasonal_naive(te)),
        "snap_model": mf(np.where(te["snap"] == 1, "SNAP day", "non-SNAP day"), te_pred),
        "snap_baseline": mf(np.where(te["snap"] == 1, "SNAP day", "non-SNAP day"), seasonal_naive(te))}

    # ---------- error analysis
    ea = te[["id", "store_id", "is_event", TARGET]].copy()
    ea["abs_err"] = np.abs(ea[TARGET] - te_pred)
    res["error_analysis"] = {
        "MAE_event_days": float(ea.loc[ea.is_event == 1, "abs_err"].mean()),
        "MAE_normal_days": float(ea.loc[ea.is_event == 0, "abs_err"].mean()),
        "worst_series_by_WAPE": (ea.groupby("id").apply(lambda d: d.abs_err.sum() / max(d[TARGET].sum(), 1))
                                 .sort_values(ascending=False).head(5).round(3).to_dict()),
        "MAE_by_store": ea.groupby("store_id", observed=True)["abs_err"].mean().round(3).to_dict()}

    # ---------- figures: comparison + one series with interval
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = list(test_comp)
    ax.bar(names, [test_comp[n]["WAPE"] * 100 for n in names], color=[GREY, "#7c8db0", NAVY])
    for i, n in enumerate(names):
        ax.text(i, test_comp[n]["WAPE"] * 100 + 0.5, f"{test_comp[n]['WAPE'] * 100:.1f}%", ha="center")
    ax.set_ylabel("WAPE on test (%)  lower = better"); ax.set_title("Model comparison on the untouched test window")
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png"); plt.close(fig)

    ex = te.assign(pred=te_pred, lo=lo, hi=hi)
    sid = ex.groupby("id")[TARGET].sum().sort_values().index[len(ex["id"].unique()) // 2]
    s = ex[ex["id"] == sid]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.fill_between(s["date"], s["lo"], s["hi"], color=AMBER, alpha=0.3, label="10th-90th percentile")
    ax.plot(s["date"], s[TARGET], color="black", lw=1, label="actual")
    ax.plot(s["date"], s["pred"], color=NAVY, lw=1.5, label="forecast")
    ax.set_title(f"Test-window forecast: {sid}"); ax.legend(loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "forecast_example.png"); plt.close(fig)

    # ---------- SHAP
    expl = shap.TreeExplainer(final)
    xs = te[selected].sample(2000, random_state=SEED)
    sv = expl.shap_values(xs)
    shap.summary_plot(sv, xs, show=False, max_display=12, plot_size=(8, 4.5))
    plt.title("SHAP: what drives the demand forecast (global)"); plt.tight_layout()
    plt.savefig(FIG / "shap_summary.png", dpi=130); plt.close()
    res["shap_mean_abs"] = pd.Series(np.abs(sv).mean(0), index=selected).sort_values(ascending=False).round(4).to_dict()
    row = xs.iloc[[0]]
    ev = shap.Explanation(values=expl.shap_values(row)[0], base_values=expl.expected_value, data=row.iloc[0].values,
                          feature_names=selected)
    shap.plots.waterfall(ev, max_display=10, show=False)
    plt.title("SHAP: one forecast explained (local)", fontsize=10); plt.tight_layout()
    plt.savefig(FIG / "shap_local.png", dpi=130, bbox_inches="tight"); plt.close()

    # ---------- save artefacts
    joblib.dump({"model": final, "q10": q10, "q90": q90, "features": selected, "best_params": best,
                 "rounds": best_iter, "residual_sd_val": res_sd}, MODELS / "forecaster.joblib")
    te_out = te[["id", "store_id", "item_id", "state_id", "day_num", "date", "snap", "sell_price", TARGET]].copy()
    te_out["forecast"], te_out["q10"], te_out["q90"] = te_pred, lo, hi
    va_out.to_csv(ROOT / "data" / "processed" / "forecasts_validation.csv", index=False)
    te_out.to_csv(ROOT / "data" / "processed" / "forecasts_test.csv", index=False)
    res["residual_sd_validation"] = res_sd
    res["runtime_seconds"] = round(time.time() - t0, 1)
    (ROOT / "reports" / "forecast_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ["rows", "windows", "validation_comparison", "test_comparison",
                                          "requirement_nfr1", "calibration", "runtime_seconds"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
