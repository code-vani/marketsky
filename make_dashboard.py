"""Build dashboard.html: one file with three pages (decision, results, risk and trades).

    python make_dashboard.py      # run run_all.py first; then open dashboard.html

It reads results/results.json and reruns the same rules system. It never writes to results/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import backtest as bt  # noqa: E402
import data as dd  # noqa: E402
import factors as fx  # noqa: E402
import risk  # noqa: E402

START, TEST_START = "2012-01-01", "2023-01-01"
HELPED = {"trend": "Yes", "momentum": "No, slightly hurt", "fear_curve": "A little",
          "credit": "Yes, the most", "global_agreement": "No, very slightly hurt"}


def collect() -> dict:
    """Everything the page shows, as plain lists and numbers."""
    results = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    df = dd.load()
    raw = fx.raw_factors(df)
    votes = fx.scores(raw)
    daily, log, halts = risk.simulate(df, votes, START)
    days = daily.index
    bh = bt.buy_and_hold(df).reindex(days)
    drop = results["tests"]["drop_one_factor_rules"]
    years = bt.yearly_table(daily["ret"], bh)
    months = risk.monthly_results(daily["ret"], risk.Limits().monthly_target)
    columns = ["entry_date", "exit_date", "size_pct", "profit_pct_of_capital", "entry_reason", "exit_reason"]
    return {
        "date": [str(d.date()) for d in days],
        "split": int(days.searchsorted(TEST_START)),
        "spy": df["spy_close"].reindex(days).round(2).tolist(),
        "votes": votes[fx.FACTOR_NAMES].reindex(days).to_numpy().tolist(),
        "raw": raw[fx.FACTOR_NAMES].reindex(days).round(4).to_numpy().tolist(),
        "pos": daily["position"].round(3).tolist(),
        "ret": daily["ret"].round(7).tolist(),
        "bhret": bh.round(7).tolist(),
        "perf": results["rules_with_limits"]["performance"],
        "bh": {period: rows[0] for period, rows in results["rules"].items()},
        "years": [[int(y), r["strategy"], r["buy_and_hold"]] for y, r in years.iterrows()],
        "months": [[str(m), r] for m, r in months["return"].items()],
        "trades": log[columns].astype({"entry_date": str, "exit_date": str}).to_numpy().tolist(),
        "halts": len(halts),
        "random": results["tests"]["random_strategies"]["share_of_random_that_beat_us"],
        "drop": [["None (all five)", drop["all five"]["sharpe"], ""]]
                + [[f.replace("_", " ").capitalize(), drop[f"without {f}"]["sharpe"], HELPED[f]] for f in fx.FACTOR_NAMES],
    }


def build() -> str:
    data = json.dumps(collect(), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = (ROOT / "dashboard_template.html").read_text(encoding="utf-8")
    three = (ROOT / "vendor" / "three.min.js").read_text(encoding="utf-8")  # 3D library, built in so the page works offline
    return page.replace("/*THREE*/", three).replace("/*DATA*/", data)


if __name__ == "__main__":
    target = ROOT / "dashboard.html"
    target.write_text(build(), encoding="utf-8")
    print(f"wrote {target.name} ({target.stat().st_size / 1024:.0f} KB)")
