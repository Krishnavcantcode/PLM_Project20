"""Stage 4: the inventory decision (the reinforcement learning part of Project 20).

A simulator replays REAL daily demand for 200 item-store series and compares 3 ordering policies:
  1. Classic (s, S) reorder rule   - fixed numbers from history + EOQ batch size (what many stores use)
  2. Forecast + safety stock       - same (s, S) logic, but the reorder point follows the demand forecast
  3. Q-learning agent              - learns how much to order by trial and reward

Timeline of one simulated day t (for every series at once):
  morning: deliveries due today arrive -> agent sees stock + forecast -> places an order
           (arrives after LEAD_TIME days) -> customers arrive: served = min(stock, demand),
           the rest is a lost sale -> holding cost is paid on what is left on the shelf.

RL training uses the VALIDATION window with forecasts from a model that never saw it.
All three policies are compared on the untouched TEST window.

Cost assumptions (US$, documented as assumptions, not measured):
  holding cost  = 1% of item price per unit per day  (cash tied up, space, spoilage of food)
  lost sale     = 30% of item price per unit         (lost gross margin)
  ordering cost = $2 per order per item-store        (handling, admin)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CAT_FEATURES, TARGET, TEST_END, TRAIN_END, VAL_END, add_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
NAVY, AMBER, GREY, GREEN = "#14284b", "#e0a526", "#b8c4d8", "#3c8d5a"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

LEAD_TIME = 2
PROTECT = LEAD_TIME + 1            # days an order must cover (lead time + 1 review day)
HOLD_RATE, LOST_RATE, ORDER_COST = 0.01, 0.30, 2.0
Z = 1.65                           # safety factor (~95% one-sided)
RATIO_BINS = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])   # 9 stock states
ACTIONS = np.array([0, 1, 2, 3, 4, 6])                                # order = a x avg daily forecast
SEED = 7


def window_matrix(df: pd.DataFrame, col: str, lo: int, hi: int) -> np.ndarray:
    w = df[(df.day_num > lo) & (df.day_num <= hi)].pivot(index="id", columns="day_num", values=col)
    return w.sort_index().to_numpy(dtype=float)


def build_inputs():
    raw = pd.read_csv(ROOT / "data" / "processed" / "m5_subset.csv", parse_dates=["date"])
    df = add_features(raw)
    bundle = joblib.load(ROOT / "models" / "forecaster.joblib")
    feats, params, rounds = bundle["features"], bundle["best_params"], bundle["rounds"]

    # train-only model -> honest forecasts for the validation window (RL training data)
    p = {"objective": "tweedie", "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 42,
         "num_threads": 2, **params}
    tr = df[(df.day_num <= TRAIN_END) & df.usable]
    m_tr = lgb.train(p, lgb.Dataset(tr[feats], tr[TARGET], categorical_feature=[c for c in CAT_FEATURES if c in feats]),
                     num_boost_round=rounds)
    df["fc_val_model"] = np.clip(m_tr.predict(df[feats]), 0, None)
    df["fc_final_model"] = np.clip(bundle["model"].predict(df[feats]), 0, None)

    # demand to replay: real sales; on likely-stockout days the true demand is hidden, so we use the
    # trailing 28-day mean as an estimate (documented assumption); Christmas = store closed = 0 demand.
    df["demand"] = np.where(df["likely_stockout"], df["rmean_28"].fillna(0), df["sales"]).round()
    df.loc[df["christmas"], "demand"] = 0

    ids = sorted(df["id"].unique())
    meta = df.drop_duplicates("id").set_index("id").loc[ids, ["store_id", "item_id", "state_id"]].astype(str)
    hist = df[(df.day_num <= TRAIN_END) & df.usable].groupby("id")["sales"].agg(["mean", "std"]).loc[ids]
    resid = df[(df.day_num > TRAIN_END) & (df.day_num <= VAL_END) & df.usable]
    resid = (resid[TARGET] - resid["fc_val_model"]).groupby(resid["id"]).std().loc[ids]

    def pack(lo, hi, fc_col):
        return {"demand": window_matrix(df, "demand", lo, hi), "forecast": window_matrix(df, fc_col, lo, hi),
                "price": window_matrix(df, "sell_price", lo, hi), "snap": window_matrix(df, "snap", lo, hi),
                "dates": sorted(df[(df.day_num > lo) & (df.day_num <= hi)]["date"].unique())}
    val = pack(TRAIN_END, VAL_END, "fc_val_model")
    test = pack(VAL_END, TEST_END, "fc_final_model")
    return ids, meta, hist, resid, val, test


def protect_forecast(fc: np.ndarray, t: int) -> np.ndarray:
    """Forecast demand for days t .. t+LEAD_TIME (pads with the last day at the window end)."""
    idx = np.minimum(np.arange(t, t + PROTECT), fc.shape[1] - 1)
    return fc[:, idx].sum(axis=1)


class Sim:
    """Vectorised simulator: all series step together, one day at a time."""

    def __init__(self, data: dict, init_stock: np.ndarray):
        self.d, self.fc, self.price = data["demand"], data["forecast"], data["price"]
        self.n, self.T = self.d.shape
        self.on_hand = init_stock.copy()
        self.pipe = np.zeros((self.n, self.T + LEAD_TIME + 1))
        self.t = 0
        self.log = {k: np.zeros((self.n, self.T)) for k in
                    ["demand", "served", "lost", "on_hand", "order", "hold_cost", "lost_cost", "order_cost"]}

    def position(self):
        return self.on_hand + self.pipe[:, self.t:self.t + LEAD_TIME + 1].sum(axis=1)

    def step(self, q: np.ndarray):
        t = self.t
        self.on_hand += self.pipe[:, t]
        q = np.maximum(np.round(q), 0)
        self.pipe[:, t + LEAD_TIME] += q
        dem = self.d[:, t]
        served = np.minimum(self.on_hand, dem)
        lost = dem - served
        self.on_hand -= served
        hc = HOLD_RATE * self.price[:, t] * self.on_hand
        lc = LOST_RATE * self.price[:, t] * lost
        oc = ORDER_COST * (q > 0)
        for k, v in zip(["demand", "served", "lost", "on_hand", "order", "hold_cost", "lost_cost", "order_cost"],
                        [dem, served, lost, self.on_hand.copy(), q, hc, lc, oc]):
            self.log[k][:, t] = v
        self.t += 1
        return hc + lc + oc


def initial_stock(data):
    return np.round(protect_forecast(data["forecast"], 0) * 1.2)


# ---------------- policies
def eoq(hist, price):
    """Economic Order Quantity: Q* = sqrt(2 K D / h), the textbook batch size that balances
    ordering cost K against holding cost h (D = average daily demand)."""
    h = HOLD_RATE * np.nanmean(price, axis=1)
    return np.sqrt(2 * ORDER_COST * hist["mean"].to_numpy() / h)


def policy_sS(hist, price):
    """Classic (s, S): reorder point s from historical mean/std, order up to S = s + EOQ."""
    mu, sd = hist["mean"].to_numpy(), hist["std"].to_numpy()
    s = mu * PROTECT + Z * sd * np.sqrt(PROTECT)
    S = s + eoq(hist, price)
    return lambda sim: np.where(sim.position() <= s, S - sim.position(), 0)


def policy_forecast(resid_sd, hist, price):
    """Forecast-driven (s, S): same logic, but the reorder point moves with the demand forecast."""
    sd, q = resid_sd.to_numpy(), eoq(hist, price)

    def act(sim):
        s_t = protect_forecast(sim.fc, sim.t) + Z * sd * np.sqrt(PROTECT)
        return np.where(sim.position() <= s_t, s_t + q - sim.position(), 0)
    return act


def rl_state(sim):
    cover = protect_forecast(sim.fc, sim.t)
    ratio = sim.position() / np.maximum(cover, 1e-6)
    return np.digitize(ratio, RATIO_BINS), cover / PROTECT


def train_q(val, episodes=60):
    rng = np.random.default_rng(SEED)
    Q = np.zeros((len(RATIO_BINS) + 1, len(ACTIONS)))
    visits = np.zeros_like(Q)
    curve = []
    for ep in range(episodes):
        eps = max(0.02, 0.4 * (1 - ep / (0.7 * episodes)))
        sim = Sim(val, initial_stock(val) * rng.uniform(0.5, 1.5, val["demand"].shape[0]))
        s, daily = rl_state(sim)
        total = 0.0
        for t in range(sim.T):
            greedy = Q[s].argmax(axis=1)
            a = np.where(rng.random(sim.n) < eps, rng.integers(0, len(ACTIONS), sim.n), greedy)
            cost = sim.step(ACTIONS[a] * daily)
            # normalise reward by the value of a day's demand so big and small items count equally
            r = -cost / np.maximum(sim.price[:, t] * daily, 0.5)
            total += cost.sum()
            if sim.t < sim.T:
                s2, daily = rl_state(sim)
                target = r + 0.95 * Q[s2].max(axis=1)
            else:
                s2, target = s, r
            for st, ac, tg in zip(s, a, target):
                visits[st, ac] += 1
                Q[st, ac] += (1 / visits[st, ac] ** 0.6) * (tg - Q[st, ac])
            s = s2
        curve.append(total)
    return Q, curve


def policy_q(Q):
    return lambda sim: ACTIONS[Q[rl_state(sim)[0]].argmax(axis=1)] * rl_state(sim)[1]


def run(data, policy):
    sim = Sim(data, initial_stock(data))
    for _ in range(sim.T):
        sim.step(policy(sim))
    return sim.log


def summarise(log, meta, snap):
    tot = {k: float(v.sum()) for k, v in log.items()}
    out = {"total_cost": round(tot["hold_cost"] + tot["lost_cost"] + tot["order_cost"], 1),
           "holding_cost": round(tot["hold_cost"], 1), "lost_sales_cost": round(tot["lost_cost"], 1),
           "ordering_cost": round(tot["order_cost"], 1),
           "fill_rate": round(tot["served"] / tot["demand"], 4),
           "stockout_day_share": round(float(((log["lost"] > 0) & (log["demand"] > 0)).mean()), 4),
           "avg_units_on_shelf": round(float(log["on_hand"].mean()), 2),
           "orders_placed": int((log["order"] > 0).sum())}
    st = meta["state_id"].to_numpy()
    out["fill_rate_by_state"] = {s: round(float(log["served"][st == s].sum() / log["demand"][st == s].sum()), 4)
                                 for s in ["CA", "TX", "WI"]}
    sn = snap == 1
    out["fill_rate_snap_day"] = round(float(log["served"][sn].sum() / log["demand"][sn].sum()), 4)
    out["fill_rate_non_snap_day"] = round(float(log["served"][~sn].sum() / log["demand"][~sn].sum()), 4)
    # Fairlearn demographic parity difference on the binary outcome "shelf ran empty today"
    from fairlearn.metrics import demographic_parity_difference
    so = ((log["lost"] > 0) & (log["demand"] > 0)).astype(int).ravel()
    st_rep = np.repeat(st, log["lost"].shape[1])
    out["stockout_rate_by_state"] = {s: round(float(so[st_rep == s].mean()), 4) for s in ["CA", "TX", "WI"]}
    out["dpd_stockout_state"] = round(float(demographic_parity_difference(so, so, sensitive_features=st_rep)), 4)
    out["dpd_stockout_snap"] = round(float(demographic_parity_difference(so, so, sensitive_features=snap.ravel())), 4)
    fr = out["fill_rate_by_state"]
    out["ethical_req_1_state_gap_pp"] = round((max(fr.values()) - min(fr.values())) * 100, 2)
    out["ethical_req_1_met"] = out["ethical_req_1_state_gap_pp"] <= 2.0
    out["ethical_req_2_snap_gap_pp"] = round((out["fill_rate_snap_day"] - out["fill_rate_non_snap_day"]) * 100, 2)
    out["ethical_req_2_met"] = out["ethical_req_2_snap_gap_pp"] >= -1.0
    return out


def main():
    ids, meta, hist, resid, val, test = build_inputs()
    Q, curve = train_q(val)
    policies = {"Classic (s,S) rule": policy_sS(hist, test["price"]),
                "Forecast + safety stock": policy_forecast(resid, hist, test["price"]),
                "Q-learning agent": policy_q(Q)}
    results, logs = {}, {}
    for name, pol in policies.items():
        logs[name] = run(test, pol)
        results[name] = summarise(logs[name], meta, test["snap"])
    # also report RL on its own training window (to show it learnt something there)
    train_window = {n: summarise(run(val, p), meta, val["snap"]) for n, p in policies.items()}

    res = {"assumptions": {"lead_time_days": LEAD_TIME, "holding_cost": "1% of price per unit-day",
                           "lost_sale_cost": "30% of price per unit", "order_cost": "$2 per order",
                           "safety_factor_z": Z, "stockout_days_demand": "estimated with trailing 28-day mean",
                           "test_window": f"{pd.Timestamp(test['dates'][0]).date()} to {pd.Timestamp(test['dates'][-1]).date()}",
                           "series": len(ids)},
           "test": results, "validation_window_rl_training": train_window,
           "q_table": {"states": ["IP/cover < 0.25"] + [f"{a}-{b}" for a, b in zip(RATIO_BINS[:-1], RATIO_BINS[1:])] + ["> 3.0"],
                       "actions_days_of_forecast": ACTIONS.tolist(),
                       "greedy_action_per_state": ACTIONS[Q.argmax(axis=1)].tolist()},
           "rl_training_cost_curve": [round(c, 1) for c in curve]}
    base = results["Classic (s,S) rule"]["total_cost"]
    for n in results:
        results[n]["cost_vs_classic_pct"] = round((results[n]["total_cost"] / base - 1) * 100, 1)
    (ROOT / "reports" / "inventory_results.json").write_text(json.dumps(res, indent=2))
    np.save(ROOT / "models" / "q_table.npy", Q)

    # ---------- figures
    names = list(results)
    cols = [GREY, NAVY, AMBER]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    comp = pd.DataFrame({n: [results[n]["holding_cost"], results[n]["lost_sales_cost"], results[n]["ordering_cost"]]
                         for n in names}, index=["holding", "lost sales", "ordering"]).T
    comp.index = [n.replace(" ", "\n", 1) for n in comp.index]
    comp.plot.bar(stacked=True, ax=axes[0], color=[NAVY, "#d46a6a", GREY], rot=0, fontsize=8)
    axes[0].set_title("Total cost on test window ($)"); axes[0].legend(fontsize=8)
    axes[1].bar(range(3), [results[n]["fill_rate"] * 100 for n in names], color=cols)
    axes[1].set_xticks(range(3), [n.replace(" ", "\n", 1) for n in names], fontsize=8)
    axes[1].set_ylim(80, 100); axes[1].set_title("Fill rate (% of demand served)")
    for i, n in enumerate(names):
        axes[1].text(i, results[n]["fill_rate"] * 100 + 0.3, f"{results[n]['fill_rate'] * 100:.1f}", ha="center")
    axes[2].bar(range(3), [results[n]["avg_units_on_shelf"] for n in names], color=cols)
    axes[2].set_xticks(range(3), [n.replace(" ", "\n", 1) for n in names], fontsize=8)
    axes[2].set_title("Average units on shelf")
    fig.tight_layout(); fig.savefig(FIG / "policy_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(np.array(curve) / 1000, color=NAVY)
    ax.set_xlabel("training episode (one pass over the 84-day validation window)")
    ax.set_ylabel("total cost ($ thousand)"); ax.set_title("Q-learning: cost falls as the agent learns")
    fig.tight_layout(); fig.savefig(FIG / "rl_learning_curve.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(5)
    labels = ["CA", "TX", "WI", "SNAP day", "non-SNAP"]
    for i, n in enumerate(names):
        r = results[n]
        vals = [r["fill_rate_by_state"][s] * 100 for s in ["CA", "TX", "WI"]] + [r["fill_rate_snap_day"] * 100,
                                                                              r["fill_rate_non_snap_day"] * 100]
        ax.bar(x + (i - 1) * 0.27, vals, width=0.27, color=cols[i], label=n)
    ax.set_xticks(x, labels); ax.set_ylim(80, 100); ax.set_ylabel("fill rate %")
    ax.set_title("Fairness: is any group served worse?"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fairness_fill_rate.png"); plt.close(fig)

    # one series, stock over time under each policy
    i = ids.index(sorted(ids, key=lambda k: -hist.loc[k, "mean"])[len(ids) // 3])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    dates = pd.to_datetime(test["dates"])
    ax.bar(dates, test["demand"][i], color=GREY, label="real demand")
    for n, c in zip(names, cols):
        ax.plot(dates, logs[n]["on_hand"][i], color=c if c != GREY else "black", lw=1.4, label=f"stock: {n}")
    ax.set_title(f"Stock on shelf, {ids[i]} (test window)"); ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "stock_trace.png"); plt.close(fig)

    print(json.dumps({"test": results, "greedy": res["q_table"]["greedy_action_per_state"],
                      "curve_first_last": [curve[0], curve[-1]]}, indent=1))


if __name__ == "__main__":
    main()
