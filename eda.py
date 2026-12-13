"""Stage 2: Exploratory Data Analysis (Studio 4 / Report Chapter 6).

Produces figures in reports/figures/ and the numbers in reports/eda_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, AMBER = "#14284b", "#e0a526"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"])
    out = {}

    # ---- shape and types
    out["shape"] = list(df.shape)
    out["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}

    # ---- completeness: missing values by column
    miss = df.isna().sum()
    out["missing_by_column"] = {k: int(v) for k, v in miss[miss > 0].items()}
    fig, ax = plt.subplots(figsize=(6, 3))
    (miss[miss > 0] / len(df) * 100).sort_values().plot.barh(ax=ax, color=NAVY)
    ax.set_xlabel("% of rows missing"); ax.set_title("Missing values by column")
    fig.tight_layout(); fig.savefig(FIG / "eda_missing.png"); plt.close(fig)

    # ---- uniqueness
    out["duplicate_rows"] = int(df.duplicated(["id", "d"]).sum())

    # ---- descriptive statistics of daily unit sales and price
    def describe(s):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        return {"mean": round(s.mean(), 3), "median": float(s.median()), "variance": round(s.var(ddof=0), 3),
                "std": round(s.std(ddof=0), 3), "min": float(s.min()), "max": float(s.max()),
                "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1)}
    out["describe_sales"] = describe(df["sales"])
    out["describe_price"] = describe(df["sell_price"].dropna())

    # ---- outliers with the IQR rule (per series, because items sell at different levels)
    g = df.groupby("id")["sales"]
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    df["iqr_outlier"] = df["sales"] > upper
    out["iqr_outliers_rows"] = int(df["iqr_outlier"].sum())
    out["iqr_outliers_pct"] = round(df["iqr_outlier"].mean() * 100, 2)
    out["iqr_outliers_on_event_days_pct"] = round(df.loc[df["iqr_outlier"], "is_event"].mean() * 100, 1)
    out["event_day_share_pct"] = round(df["is_event"].mean() * 100, 1)

    # ---- data quality issues
    out["issue_christmas_rows"] = int(df["christmas"].sum())
    out["issue_christmas_mean_sales"] = round(df.loc[df["christmas"], "sales"].mean(), 3)
    out["issue_normal_mean_sales"] = round(df.loc[~df["christmas"], "sales"].mean(), 3)
    out["issue_stockout_rows"] = int(df["likely_stockout"].sum())
    out["issue_stockout_pct"] = round(df["likely_stockout"].mean() * 100, 2)
    out["issue_stockout_series_affected"] = int(df.groupby("id")["likely_stockout"].any().sum())
    out["issue_zero_sales_pct"] = round((df["sales"] == 0).mean() * 100, 2)
    out["issue_missing_price_rows"] = int(df["sell_price"].isna().sum())

    # ---- distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].hist(df["sales"], bins=60, color=NAVY)
    axes[0].set_title("Daily unit sales (right-skewed)"); axes[0].set_xlabel("units per day")
    axes[1].hist(np.log1p(df["sales"]), bins=40, color=AMBER)
    axes[1].set_title("After log(1 + x)"); axes[1].set_xlabel("log(1 + units)")
    fig.tight_layout(); fig.savefig(FIG / "eda_distribution.png"); plt.close(fig)

    # ---- boxplot by store (outliers visible)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    sns.boxplot(data=df, x="store_id", y="sales", color="#dfe7f3", fliersize=1, ax=ax)
    ax.set_title("Daily sales by store (dots = IQR outliers)"); ax.set_xlabel(""); ax.set_ylabel("units/day")
    fig.tight_layout(); fig.savefig(FIG / "eda_boxplot_store.png"); plt.close(fig)

    # ---- timeline: total daily sales, Christmas dips visible
    daily = df.groupby("date")["sales"].sum()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(daily.index, daily.values, color=NAVY, lw=0.6)
    xmas = daily[(daily.index.month == 12) & (daily.index.day == 25)]
    ax.scatter(xmas.index, xmas.values, color="red", zorder=3, label="Christmas (stores closed)")
    ax.set_title("Total daily units sold, 200 item-store series"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "eda_timeline.png"); plt.close(fig)

    # ---- weekday pattern
    wd = df.groupby("weekday")["sales"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    out["weekday_mean_sales"] = {k: round(v, 2) for k, v in wd.items()}
    fig, ax = plt.subplots(figsize=(6, 3))
    wd.plot.bar(ax=ax, color=NAVY); ax.set_title("Average units/day by weekday"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(FIG / "eda_weekday.png"); plt.close(fig)

    # ---- SNAP effect by state (fairness-relevant group)
    snap = df[~df["christmas"]].groupby(["state_id", "snap"])["sales"].mean().unstack()
    snap.columns = ["Non-SNAP day", "SNAP day"]
    out["snap_mean_sales"] = {s: {k: round(v, 2) for k, v in r.items()} for s, r in snap.iterrows()}
    out["snap_uplift_pct"] = {s: round((r["SNAP day"] / r["Non-SNAP day"] - 1) * 100, 1) for s, r in snap.iterrows()}
    fig, ax = plt.subplots(figsize=(6, 3))
    snap.plot.bar(ax=ax, color=["#b8c4d8", AMBER]); ax.set_title("Average units/day: SNAP vs non-SNAP days")
    ax.set_xlabel("state"); ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(FIG / "eda_snap.png"); plt.close(fig)

    # ---- correlation heatmap (Pearson) of numeric and simple derived features
    tmp = df.sort_values(["id", "day_num"]).copy()
    tmp["lag_7"] = tmp.groupby("id")["sales"].shift(7)
    tmp["lag_28"] = tmp.groupby("id")["sales"].shift(28)
    tmp["roll_mean_7"] = tmp.groupby("id")["sales"].transform(lambda s: s.shift(7).rolling(7).mean())
    cols = ["sales", "lag_7", "lag_28", "roll_mean_7", "sell_price", "snap", "wday", "month", "is_event"]
    corr = tmp[cols].astype(float).corr()
    out["corr_with_sales"] = {k: round(v, 3) for k, v in corr["sales"].items()}
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, cbar=False)
    ax.set_title("Pearson correlation")
    fig.tight_layout(); fig.savefig(FIG / "eda_correlation.png"); plt.close(fig)

    # ---- a censored-demand example
    ex_id = df[df["likely_stockout"]].groupby("id").size().sort_values(ascending=False).index[0]
    ex = df[df["id"] == ex_id].set_index("date")
    run_dates = ex.index[ex["likely_stockout"]]
    window = ex.loc[run_dates.min() - pd.Timedelta(days=45): run_dates.min() + pd.Timedelta(days=45)]
    out["stockout_example_id"] = ex_id
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(window.index, window["sales"], color=NAVY, lw=1)
    so = window[window["likely_stockout"]]
    ax.scatter(so.index, so["sales"], color="red", s=10, zorder=3, label="likely stockout (zero = hidden demand)")
    ax.set_title(f"Censored demand example: {ex_id}"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "eda_stockout_example.png"); plt.close(fig)

    (ROOT / "reports" / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "dtypes"}, indent=2, default=str))


if __name__ == "__main__":
    main()
