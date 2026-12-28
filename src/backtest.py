"""Backtest engine and performance metrics.

Timing (this is what prevents looking into the future):
  * The signal for day t is computed from data up to the CLOSE of day t.
  * We trade at the OPEN of day t+1.
  * The overnight move (close t -> open t+1) belongs to the OLD position.
  * The intraday move (open t+1 -> close t+1) belongs to the NEW position.
  * Every change of position pays a cost proportional to the size of the change.
Cash held overnight earns the 3-month T-bill rate (column `cash_return`; 0 if the column is absent).
A short position earns interest on its capital only, not on the sale proceeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_COST = 0.0005  # 0.05% per unit of position traded (5 basis points)


def strategy_returns(df: pd.DataFrame, signal: pd.Series, cost: float = DEFAULT_COST,
                     extra_lag: int = 0) -> pd.DataFrame:
    """signal: +1 long, 0 flat, -1 short, decided at each date's close.

    extra_lag delays the signal by that many extra days (used in the robustness test).
    Returns a frame with the position held each day and the net daily return.
    """
    sig = signal.reindex(df.index).fillna(0.0)
    held = sig.shift(1 + extra_lag).fillna(0.0)          # position held DURING day t
    prev = held.shift(1).fillna(0.0)                      # position held during day t-1
    overnight = df["spy_open"] / df["spy_close"].shift(1) - 1
    intraday = df["spy_close"] / df["spy_open"] - 1
    interest = (1 - prev).clip(0, 1) * df.get("cash_return", 0.0)
    gross = (1 + prev * overnight + interest) * (1 + held * intraday) - 1
    net = gross - cost * (held - prev).abs()
    out = pd.DataFrame({"position": held, "ret": net}).iloc[1:]
    return out


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return df["spy_close"].pct_change().dropna().rename("ret")


def equity(ret: pd.Series) -> pd.Series:
    return (1 + ret).cumprod()


def max_drawdown(ret: pd.Series) -> float:
    eq = equity(ret)
    return float((eq / eq.cummax() - 1).min())


def metrics(ret: pd.Series, position: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    n = len(ret)
    if n == 0:
        return {}
    total = float((1 + ret).prod() - 1)
    years = n / TRADING_DAYS
    cagr = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    vol = float(ret.std() * np.sqrt(TRADING_DAYS))
    sharpe = float(ret.mean() / ret.std() * np.sqrt(TRADING_DAYS)) if ret.std() > 0 else 0.0
    mdd = max_drawdown(ret)
    yearly = ret.groupby(ret.index.year).apply(lambda r: (1 + r).prod() - 1)
    m = {
        "total_return": round(total, 4),
        "cagr": round(float(cagr), 4),
        "volatility": round(vol, 4),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(mdd, 4),
        "calmar": round(float(cagr / abs(mdd)), 3) if mdd < 0 else None,
        "worst_year": f"{int(yearly.idxmin())}: {yearly.min():.1%}",
        "best_year": f"{int(yearly.idxmax())}: {yearly.max():.1%}",
        "days": n,
    }
    if position is not None:
        pos = position.reindex(ret.index).fillna(0.0)
        m["trades"] = int((pos.diff().abs().fillna(0) > 0).sum())
        m["time_in_market"] = round(float((pos != 0).mean()), 3)
        m["avg_exposure"] = round(float(pos.abs().mean()), 3)
    return m


def yearly_table(strategy: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    s = strategy.groupby(strategy.index.year).apply(lambda r: (1 + r).prod() - 1)
    b = benchmark.reindex(strategy.index).groupby(strategy.index.year).apply(lambda r: (1 + r).prod() - 1)
    t = pd.DataFrame({"strategy": s, "buy_and_hold": b})
    t["difference"] = t["strategy"] - t["buy_and_hold"]
    return t.round(4)
