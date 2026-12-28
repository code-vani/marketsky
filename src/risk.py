"""Risk limits, position size and trade log for the rules system (long or cash).

The limit values were set by reasoning, not by trying alternatives. The final form of the overall limit
(it never restarts, and positions shrink close to it) was chosen after seeing results, including the test
years. It replaced a first version (`room_per_trade=None`) that paused and restarted from a new peak, so
losses could add up beyond the limit. REPORT.md explains the change; both are reported.

Timing is the same as in backtest.py: decide at the close, trade at the next open. The one
exception is the stop-loss, a resting order that can fill during the day. If the market opens
below the stop, it fills at the open, so a loss can be larger than the limit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest import DEFAULT_COST
from factors import BUY_AT, FACTOR_NAMES


@dataclass(frozen=True)
class Limits:
    stop_loss: float = 0.05       # leave a trade when the price is 5% below entry
    risk_per_trade: float = 0.05  # share of capital a stopped trade may lose (before gaps and costs)
    max_drawdown: float = 0.15    # stop trading when capital is 15% below its peak
    stop_wait: int = 5            # full trading days out of the market after a stop-loss
    room_per_trade: float | None = 0.5  # a stopped trade may use at most half of the loss still allowed
    halt_days: int = 21           # only if room_per_trade is None: days out before restarting from a new peak
    monthly_target: float = 0.01  # tracked only: hitting it does not close a trade

    @property
    def position_size(self) -> float:
        """Largest share of capital per trade: a stopped trade then loses `risk_per_trade`. No leverage."""
        return min(self.risk_per_trade / self.stop_loss, 1.0)

    def size_now(self, capital: float, peak: float) -> float:
        """Position size for a new trade. It shrinks as capital gets close to the overall limit."""
        if self.room_per_trade is None:
            return self.position_size
        room = 1 - peak * (1 - self.max_drawdown) / capital  # share of capital that may still be lost
        return min(self.position_size, max(room, 0.0) * self.room_per_trade / self.stop_loss)


def explain(total: float, votes: pd.Series) -> str:
    """Example: 'score +3 (trend +1, momentum +1, fear_curve +0, credit +1, global_agreement +0)'."""
    return f"score {int(total):+d} (" + ", ".join(f"{f} {int(votes[f]):+d}" for f in FACTOR_NAMES) + ")"


def simulate(df: pd.DataFrame, scores: pd.DataFrame, start: str, limits: Limits = Limits(),
             cost: float = DEFAULT_COST) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Trade the rules system with limits from `start` onward.

    Returns (daily position and return, trade log, dates on which the overall limit was hit).
    """
    total = scores[FACTOR_NAMES].sum(axis=1).reindex(df.index)
    votes = scores.reindex(df.index)
    dates = df.index
    opens, lows, closes = (df[c].to_numpy() for c in ("spy_open", "spy_low", "spy_close"))
    interest = df["cash_return"].to_numpy() if "cash_return" in df else np.zeros(len(df))
    first = max(int(dates.searchsorted(pd.Timestamp(start))), 1)

    cash, shares, peak, equity = 1.0, 0.0, 1.0, 1.0
    trade: dict = {}
    blocked_until, halted = 0, False
    daily, trades, halts = [], [], []

    def sell(i: int, price: float, reason: str) -> None:
        nonlocal cash, shares
        cash += shares * price * (1 - cost)
        shares = 0.0
        trades.append({**trade, "exit_date": dates[i].date(), "exit_price": round(price, 4),
                       "days_held": i - trade["i"] + 1,
                       "profit_pct_of_capital": round(100 * (cash / trade["capital"] - 1), 3),
                       "exit_reason": reason})

    for i in range(first, len(df)):
        before = equity
        cash *= 1 + interest[i]                           # earned since yesterday's close
        wants_long = total.iloc[i - 1] >= BUY_AT          # known at yesterday's close

        # 1. at the open: act on yesterday's decision
        if halted and i >= blocked_until and limits.room_per_trade is None:
            halted, peak = False, equity
        if shares and halted:
            sell(i, opens[i], f"OVERALL LIMIT: capital {limits.max_drawdown:.0%} or more below its peak")
        elif shares and not wants_long:
            sell(i, opens[i], "SIGNAL: " + explain(total.iloc[i - 1], votes.iloc[i - 1]))
        elif not shares and wants_long and not halted and i >= blocked_until:
            size = limits.size_now(cash, peak)
            trade = {"entry_date": dates[i].date(), "entry_price": round(opens[i], 4),
                     "size_pct": round(100 * size, 1),
                     "entry_reason": "BUY: " + explain(total.iloc[i - 1], votes.iloc[i - 1]),
                     "i": i, "capital": cash, "stop": opens[i] * (1 - limits.stop_loss)}
            spend = cash * size
            shares = spend / (opens[i] * (1 + cost))
            cash -= spend

        # 2. during the day: the stop-loss order
        held = shares * opens[i] / (cash + shares * opens[i])
        if shares and lows[i] <= trade["stop"]:
            gap = opens[i] < trade["stop"]
            sell(i, min(opens[i], trade["stop"]),
                 f"STOP-LOSS: {limits.stop_loss:.0%} below entry" + (" (opened below the stop)" if gap else ""))
            blocked_until = max(blocked_until, i + 1 + limits.stop_wait)

        # 3. at the close: value the account and check the overall limit
        equity = cash + shares * closes[i]
        peak = max(peak, equity)
        if not halted and equity / peak - 1 <= -limits.max_drawdown:
            halted, blocked_until = True, i + 2 + limits.halt_days  # sold at the next open, then the wait
            halts.append(str(dates[i].date()))
        daily.append((held, equity / before - 1))

    if shares:
        sell(len(df) - 1, closes[-1], "END OF DATA: trade still open, valued at the last close")
    out = pd.DataFrame(daily, columns=["position", "ret"], index=dates[first:])
    log = pd.DataFrame(trades).drop(columns=["i", "capital", "stop"], errors="ignore")
    return out, log, halts


def monthly_results(ret: pd.Series, target: float) -> pd.DataFrame:
    m = (1 + ret).groupby(ret.index.to_period("M")).prod() - 1
    return pd.DataFrame({"return": m.round(4), "target": target, "target_hit": m >= target}).rename_axis("month")


def trade_metrics(log: pd.DataFrame, ret: pd.Series, limits: Limits = Limits()) -> dict:
    """Win rate and results against the targets. Trades count in the period in which they closed."""
    entries, exits = pd.to_datetime(log["entry_date"]), pd.to_datetime(log["exit_date"])
    t = log[(exits >= ret.index[0]) & (exits <= ret.index[-1])]
    p = t["profit_pct_of_capital"]
    months = monthly_results(ret, limits.monthly_target)
    return {
        "trades": int(entries.between(ret.index[0], ret.index[-1]).sum() + (~t["exit_reason"].str.startswith("END")).sum()),
        "closed_trades": int(len(t)),
        "win_rate": round(float((p > 0).mean()), 4) if len(t) else None,
        "average_win_pct": round(float(p[p > 0].mean()), 3) if (p > 0).any() else None,
        "average_loss_pct": round(float(p[p <= 0].mean()), 3) if (p <= 0).any() else None,
        "worst_trade_pct": round(float(p.min()), 3) if len(t) else None,
        "stop_loss_exits": int(t["exit_reason"].str.startswith("STOP-LOSS").sum()),
        "stop_loss_gaps": int(t["exit_reason"].str.contains("opened below").sum()),
        "months": int(len(months)),
        "months_target_hit": int(months["target_hit"].sum()),
        "share_of_months_target_hit": round(float(np.mean(months["target_hit"])), 4),
        "average_month": round(float(months["return"].mean()), 4),
    }
