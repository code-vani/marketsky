"""Run everything: data checks, rules system, ML system, robustness tests, charts, result files.

    python run_all.py

Periods:
  validation 2012-2022: used to choose the ML settings (the rules have no fitted settings)
  test       2023-2026: never used to choose settings. It is not perfectly clean: version 2 of the
             risk model was designed after version 1's test results were seen (see REPORT.md)
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import backtest as bt  # noqa: E402
import data as dd  # noqa: E402
import factors as fx  # noqa: E402
import ml  # noqa: E402
import risk  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
VAL = ("2012-01-01", "2022-12-31")
TEST = ("2023-01-01", "2026-12-31")
ALL = ("2012-01-01", "2026-12-31")
PERIODS = {"validation 2012-2022": VAL, "test 2023-2026": TEST, "all 2012-2026": ALL}


def window(s, span):
    return s.loc[span[0]:span[1]]


def run_strategy(df, signal, span, cost=bt.DEFAULT_COST, extra_lag=0):
    r = bt.strategy_returns(df, signal, cost, extra_lag)
    return window(r["ret"], span), window(r["position"], span)


def table_row(name, ret, pos=None):
    m = bt.metrics(ret, pos)
    m["name"] = name
    return m


def run_with_limits(df, sc):
    """Rules system plus stop-loss, position size, overall limit and monthly target. Writes the trade log."""
    limits = risk.Limits()
    daily, log, halts = risk.simulate(df, sc, ALL[0], limits)
    log.to_csv(RES / "trade_log.csv", index=False)
    risk.monthly_results(daily["ret"], limits.monthly_target).to_csv(RES / "monthly_vs_target.csv")
    info = {"limits": {**asdict(limits), "position_size": limits.position_size}, "overall_limit_hit_on": halts, "performance": {}}
    rows = []
    for label, span in PERIODS.items():
        d = window(daily, span)
        m = table_row("Rules with risk limits", d["ret"], d["position"])
        info["performance"][label] = {**m, **risk.trade_metrics(log, d["ret"], limits)}
        m["trades"] = info["performance"][label]["trades"]  # buys and sells; the daily position also drifts with the price
        rows.append({"period": label, **m})
    # comparison only: risking 2% of capital per trade gives a 40% position
    small, _, _ = risk.simulate(df, sc, ALL[0], risk.Limits(risk_per_trade=0.02))
    info["comparison_2pct_risk_per_trade"] = bt.metrics(small["ret"])
    # comparison only: the first version of the overall limit, which restarted from a new peak
    first, _, first_halts = risk.simulate(df, sc, ALL[0], risk.Limits(room_per_trade=None))
    info["comparison_restart_after_limit"] = {
        "overall_limit_hit_on": first_halts,
        **{label: bt.metrics(window(first["ret"], span)) for label, span in PERIODS.items()}}
    return info, rows, daily["ret"]


def run_rules(df, sig_long, sig_long_short, bh_ret):
    """Buy and hold against the two versions of the rules system, for each period."""
    rows = {}
    for label, span in PERIODS.items():
        r_long, p_long = run_strategy(df, sig_long, span)
        r_ls, p_ls = run_strategy(df, sig_long_short, span)
        rows[label] = [
            table_row("Buy and hold SPY", window(bh_ret, span)),
            table_row("Rules (long or cash)", r_long, p_long),
            table_row("Rules (long/short)", r_ls, p_ls),
        ]
    return rows


def run_ml(df, feats, kind, scaled=False, tag=None):
    """Choose settings on validation, then predict the test period with them.

    Returns (results for the report, chosen settings, trading signal, probabilities).
    """
    tag = tag or kind
    close = df["spy_close"]
    no_interest = df.drop(columns="cash_return")  # settings were chosen before interest on cash was added; keep it that way
    cfgs = ml.grid(kind, scaled)
    cache: dict = {}   # settings that differ only in the trading rule share one model
    res = []
    for cfg in cfgs:
        key = (cfg.kind, cfg.model, cfg.horizon, cfg.strength)
        if key not in cache:
            cache[key] = ml.walk_forward(feats, close, cfg, ml.VALIDATION_YEARS)
        prob, train_fit, y_all = cache[key]
        r, p = run_strategy(no_interest, ml.to_signal(prob, cfg), VAL)
        m = bt.metrics(r, p)
        cls = ml.classification_report(prob, y_all, train_fit, ml.cls_cutoff(cfg))
        res.append({
            "config": cfg.label(),
            **{k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "trades", "time_in_market", "avg_exposure")},
            "val_auc": cls["auc"], "val_balanced_accuracy": cls["balanced_accuracy"],
            "train_accuracy": cls["mean_train_accuracy"], "val_accuracy": cls["accuracy"],
        })
    vr = pd.DataFrame(res)
    vr.sort_values("sharpe", ascending=False).to_csv(RES / f"ml_{tag}_validation_search.csv", index=False)

    # choose on validation only; ignore settings that are simply "always fully in the market"
    eligible = vr[vr["avg_exposure"] < 0.97]
    chosen = (eligible if len(eligible) else vr).sort_values("sharpe", ascending=False).iloc[0]
    best = next(c for c in cfgs if c.label() == chosen["config"])
    prob_v, tr_v, y_all = cache[(best.kind, best.model, best.horizon, best.strength)]
    prob_t, tr_t, _ = ml.walk_forward(feats, close, best, ml.TEST_YEARS)
    prob_all = pd.concat([prob_v, prob_t])
    sig = ml.to_signal(prob_all, best)

    performance = {}
    for label, span in PERIODS.items():
        r, p = run_strategy(df, sig, span)
        performance[label] = table_row(f"ML-{tag} ({best.model}, long or cash)", r, p)
    info = {
        "configs_tried": len(vr), "chosen": best.label(),
        "chosen_validation_sharpe": float(chosen["sharpe"]),
        "median_validation_sharpe_all_configs": round(float(vr["sharpe"].median()), 3),
        "validation_classification": ml.classification_report(prob_v, y_all, tr_v, ml.cls_cutoff(best)),
        "test_classification": ml.classification_report(prob_t, y_all, tr_t, ml.cls_cutoff(best)),
        "performance": performance,
    }
    print(f"ml[{tag}] chosen on validation:", best.label())
    return info, best, sig, prob_all


def improvement_steps(df, best1, sig1, best2, sig2, prob2):
    """What did each version-2 change add? Same probabilities, only the trading rule changes."""
    steps = {
        "v1 (five factors, all-or-nothing)": sig1,
        "v2 inputs, all-or-nothing (same 0.3 cut-off as v1)": pd.Series(np.where(prob2 < best1.cut, 1, 0), index=prob2.index),
        "v2 inputs + scaled position": ml.exposure_from_prob(prob2, best2.lo, best2.cut),
        "v2 inputs + scaled + steadier trading (final)": sig2,
    }
    out = {}
    for label, span in PERIODS.items():
        out[label] = {}
        for name, sig in steps.items():
            m = bt.metrics(*run_strategy(df, sig, span))
            out[label][name] = {k: m[k] for k in ("cagr", "sharpe", "max_drawdown", "trades", "avg_exposure")}
    return out


# ---------------------------------------------------------------------- robustness tests
def delay_test(df, sig):
    """Extra signal delay: results should get a little worse, never dramatically better."""
    return {f"+{lag} day(s)": bt.metrics(run_strategy(df, sig, ALL, extra_lag=lag)[0])["sharpe"] for lag in (0, 1, 2, 5)}


def cost_test(df, sig):
    out = {}
    for c in (0.0, 0.0005, 0.001, 0.002):
        m = bt.metrics(run_strategy(df, sig, ALL, cost=c)[0])
        out[f"{c * 1e4:.0f} bp"] = {"sharpe": m["sharpe"], "cagr": m["cagr"]}
    return out


def random_strategies_test(df, sig, n=1000):
    """Shuffle our own holding blocks: random strategies with the same exposure and number of trades."""
    ours = bt.strategy_returns(df, sig)
    ours_sharpe = bt.metrics(window(ours["ret"], ALL))["sharpe"]
    pos = ours["position"]
    blocks = [g.values for _, g in pos.groupby((pos != pos.shift()).cumsum())]
    rng = np.random.default_rng(42)
    rand = []
    for _ in range(n):
        p = pd.Series(np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]), index=pos.index)
        random_sig = p.shift(-1).fillna(0)  # undo the one-day hold shift so the same positions are held
        rand.append(bt.metrics(window(bt.strategy_returns(df, random_sig)["ret"], ALL))["sharpe"])
    rand = np.array(rand)
    return {
        "our_sharpe": ours_sharpe,
        "random_median_sharpe": round(float(np.median(rand)), 3),
        "random_95th_percentile_sharpe": round(float(np.percentile(rand, 95)), 3),
        "share_of_random_that_beat_us": round(float((rand >= ours_sharpe).mean()), 3),
    }, rand


def auc_vs_chance_test(df, models):
    """Is the risk model's AUC better than chance? Slide the true labels in time (keeps their clustering)
    and see how often a random alignment scores as well. (A model trained on shuffled labels is NOT a
    valid check here: its AUC can land far from 0.5 because the features are tied to market stress.)
    """
    out = {}
    for mname, (cfg, feats) in models.items():
        for name, years in (("validation 2012-2022", ml.VALIDATION_YEARS), ("test 2023-2026", ml.TEST_YEARS)):
            prob, _, y_all = ml.walk_forward(feats, df["spy_close"], cfg, years)
            y = y_all.reindex(prob.index).dropna()
            p, y = prob.reindex(y.index).values, y.values
            real = roc_auc_score(y, p)
            rng = np.random.default_rng(7)
            chance = np.array([roc_auc_score(np.roll(y, int(rng.integers(60, len(y) - 60))), p) for _ in range(1000)])
            out[f"{mname}, {name}"] = {
                "real_auc": round(float(real), 4), "chance_auc_median": round(float(np.median(chance)), 4),
                "chance_auc_95th_percentile": round(float(np.percentile(chance, 95)), 4),
                "p_value_share_of_chance_runs_at_least_as_good": round(float((chance >= real).mean()), 3),
            }
    return out


def drop_one_factor_test(df, sc):
    """Leave out one factor at a time to show what each one adds."""
    out = {}
    for left_out in (*fx.FACTOR_NAMES, None):
        keep = [f for f in fx.FACTOR_NAMES if f != left_out]
        m = bt.metrics(run_strategy(df, fx.rules_signal(sc[keep].sum(axis=1)).clip(lower=0), ALL)[0])
        out[f"without {left_out}" if left_out else "all five"] = {"sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"]}
    return out


def threshold_test(df, total):
    """Buy-threshold sensitivity (reported, NOT used to pick the setting)."""
    out = {}
    for b in (1, 2, 3, 4):
        m = bt.metrics(*run_strategy(df, fx.rules_signal(total, buy_at=b, sell_at=-b).clip(lower=0), ALL))
        out[f"buy at +{b}"] = {k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "time_in_market")}
    return out


def yearly_test(df, sig, name, filename):
    """Calendar-year returns against buy and hold. Also writes them to a file."""
    yt = bt.yearly_table(run_strategy(df, sig, ALL)[0], bt.buy_and_hold(df))
    yt.to_csv(RES / filename)
    down = yt["buy_and_hold"] < 0
    return yt, {
        f"years_{name}_beat_buy_and_hold": f"{int((yt['difference'] > 0).sum())} of {len(yt)}",
        f"years_{name}_lost_less_in_down_years": f"{int((down & (yt['strategy'] > yt['buy_and_hold'])).sum())} of {int(down.sum())}",
    }


def main():
    t0 = time.time()
    df = dd.load()
    problems = dd.validate(df)
    out: dict = {"data": {**dd.summary(df), "problems": problems}}
    assert not problems, problems
    print("data:", out["data"])

    # five factors -> votes -> total score -> signal
    raw = fx.raw_factors(df)
    sc = fx.scores(raw)
    total = fx.total_score(sc)
    sig_rules = fx.rules_signal(total)               # +1 buy, 0 out, -1 sell
    sig_rules_long = sig_rules.clip(lower=0)         # SELL = exit to cash
    bh_ret = bt.buy_and_hold(df)

    out["rules"] = run_rules(df, sig_rules_long, sig_rules, bh_ret)
    out["rules_with_limits"], limit_rows, limits_ret = run_with_limits(df, sc)

    X, X2 = fx.model_features(raw), fx.model_features_v2(df, raw)
    out["ml_direction"], *_ = run_ml(df, X, "up")
    out["ml_risk"], best1, sig_ml1, _ = run_ml(df, X, "stress")
    out["ml_risk_v2"], best2, sig_ml2, prob2 = run_ml(df, X2, "stress", scaled=True, tag="stress_v2")
    out["improvement_steps"] = improvement_steps(df, best1, sig_ml1, best2, sig_ml2, prob2)

    random_result, rand = random_strategies_test(df, sig_rules_long)
    yt, yearly_rules = yearly_test(df, sig_rules_long, "rules", "yearly_rules_vs_buy_and_hold.csv")
    _, yearly_v2 = yearly_test(df, sig_ml2, "ml_v2", "yearly_ml_v2_vs_buy_and_hold.csv")
    out["tests"] = {
        "delay_sharpe_rules": delay_test(df, sig_rules_long),
        "cost_sensitivity_rules": cost_test(df, sig_rules_long),
        "random_strategies": random_result,
        "risk_model_auc_vs_chance": auc_vs_chance_test(df, {"risk v1": (best1, X), "risk v2": (best2, X2)}),
        "drop_one_factor_rules": drop_one_factor_test(df, sc),
        "rules_threshold_sensitivity": threshold_test(df, total),
        **yearly_rules, **yearly_v2,
    }

    save_results(out, limit_rows, total, sig_rules, rand)
    plot_all(df, bh_ret, sig_rules_long, limits_ret, sig_ml1, sig_ml2, rand, random_result["our_sharpe"], yt)
    print(f"done in {time.time() - t0:.0f}s")


def save_results(out, limit_rows, total, sig_rules, rand):
    (RES / "results.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    flat = [{"period": label, **m} for label, rows in out["rules"].items() for m in rows]
    for key in ("ml_direction", "ml_risk", "ml_risk_v2"):
        flat += [{"period": label, **m} for label, m in out[key]["performance"].items()]
    pd.DataFrame(flat + limit_rows).to_csv(RES / "performance_table.csv", index=False)
    pd.DataFrame({"score": total, "rules_signal": sig_rules}).to_csv(RES / "daily_rules_signal.csv")
    np.save(RES / "random_sharpes.npy", rand)


def plot_all(df, bh_ret, sig_rules, limits_ret, sig_ml, sig_ml2, rand, ours_sharpe, yt):
    ra = window(bt.strategy_returns(df, sig_rules)["ret"], ALL)
    rm = window(bt.strategy_returns(df, sig_ml)["ret"], ALL)
    rm2 = window(bt.strategy_returns(df, sig_ml2)["ret"], ALL)
    rb = window(bh_ret, ALL)
    split = pd.Timestamp(TEST[0])

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    for r, lab, col in ((rb, "Buy and hold SPY", "#888"), (ra, "Rules, no limits", "#7fb2e5"), (window(limits_ret, ALL), "Rules with risk limits (main entry)", "#1f4e9c"), (rm, "ML risk v1", "#d9770688"), (rm2, "ML risk v2 (extension)", "#b45309")):
        ax[0].plot(bt.equity(r), label=lab, color=col, lw=1.6)
        eq = bt.equity(r)
        ax[1].plot(eq / eq.cummax() - 1, color=col, lw=1.2)
    ax[0].set_yscale("log"); ax[0].set_ylabel("Growth of 1 (log scale)"); ax[0].legend(loc="upper left")
    ax[1].set_ylabel("Drawdown"); ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for a in ax:
        a.axvline(split, color="k", ls="--", lw=1); a.grid(alpha=.25)
    ax[0].text(split, ax[0].get_ylim()[0] * 1.2, "  test period starts", fontsize=9)
    ax[0].set_title("Equity curve and drawdown, 2012-2026 (costs included)")
    fig.tight_layout(); fig.savefig(RES / "equity_and_drawdown.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    spy = df["spy_close"].loc[ALL[0]:]
    ax.plot(spy, color="#333", lw=1)
    pos = sig_rules.reindex(spy.index).fillna(0)
    ax.fill_between(spy.index, spy.min(), spy.max(), where=(pos == 0), color="#e11d48", alpha=.18, label="Rules say stay out / sell")
    ax.set_yscale("log"); ax.legend(loc="upper left"); ax.set_title("SPY and the days the rules system was out of the market"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(RES / "signals.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    yt[["strategy", "buy_and_hold"]].plot.bar(ax=ax, color=["#1f4e9c", "#aaa"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_title("Calendar-year return: rules system vs buy and hold"); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(RES / "yearly_returns.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rand, bins=40, color="#bbb"); ax.axvline(ours_sharpe, color="#1f4e9c", lw=2, label=f"Rules system ({ours_sharpe:.2f})")
    ax.set_title("1,000 random strategies with the same exposure and trades"); ax.set_xlabel("Sharpe ratio"); ax.legend()
    fig.tight_layout(); fig.savefig(RES / "random_strategies.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
