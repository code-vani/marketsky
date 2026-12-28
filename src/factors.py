"""The five factors. Every value at date t uses data up to and including the close of t only.

Raw values feed the ML model. Scores (-1, 0, +1) feed the rules system.
Thresholds below are fixed by design and were NOT tuned on results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TREND_WINDOW = 200
MOM_LONG, MOM_SKIP = 252, 21          # 12-month return, skipping the latest month
CREDIT_WINDOW = 50
TREND_BAND = 0.01                     # +/-1% around the 200-day average counts as neutral
FEAR_CALM, FEAR_STRESS = 0.90, 1.00   # VIX / VIX3M: below 0.90 calm, above 1.00 stress (backwardation)

BUY_AT, SELL_AT = 2, -2               # total score needed to BUY / SELL (every system uses these)

FACTOR_NAMES = ["trend", "momentum", "fear_curve", "credit", "global_agreement"]


def raw_factors(df: pd.DataFrame) -> pd.DataFrame:
    spy = df["spy_close"]
    acwx = df["acwx"]

    spy_trend = spy / spy.rolling(TREND_WINDOW).mean() - 1
    acwx_trend = acwx / acwx.rolling(TREND_WINDOW).mean() - 1
    credit_ratio = df["hyg"] / df["ief"]

    out = pd.DataFrame(index=df.index)
    out["trend"] = spy_trend
    out["momentum"] = spy.shift(MOM_SKIP) / spy.shift(MOM_LONG) - 1
    out["fear_curve"] = df["vix"] / df["vix3m"]
    out["credit"] = credit_ratio / credit_ratio.rolling(CREDIT_WINDOW).mean() - 1
    # Our own factor: do US and non-US stocks agree? Positive only when BOTH are above their trend.
    out["global_agreement"] = pd.concat([spy_trend, acwx_trend], axis=1).min(axis=1)
    out["acwx_trend"] = acwx_trend  # helper: the non-US leg, used to score "both below trend"
    # Keep the sign convention "higher = better for stocks" for the model: fear is inverted below.
    return out.dropna()


def scores(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw factor values into -1 / 0 / +1 votes."""
    s = pd.DataFrame(index=raw.index)
    s["trend"] = np.where(raw["trend"] > TREND_BAND, 1, np.where(raw["trend"] < -TREND_BAND, -1, 0))
    s["momentum"] = np.sign(raw["momentum"]).astype(int)
    s["fear_curve"] = np.where(raw["fear_curve"] < FEAR_CALM, 1, np.where(raw["fear_curve"] > FEAR_STRESS, -1, 0))
    s["credit"] = np.sign(raw["credit"]).astype(int)
    # +1 only if both markets are above trend, -1 only if both are below, 0 if they disagree.
    both_up = raw["global_agreement"] > 0
    both_down = (raw["trend"] < 0) & (raw["acwx_trend"] < 0)
    s["global_agreement"] = np.where(both_up, 1, np.where(both_down, -1, 0))
    return s.astype(int)


def total_score(sc: pd.DataFrame) -> pd.Series:
    return sc[FACTOR_NAMES].sum(axis=1)


def rules_signal(total: pd.Series, buy_at: int = BUY_AT, sell_at: int = SELL_AT) -> pd.Series:
    """+1 = BUY, 0 = STAY OUT, -1 = SELL (decided at the close of the day)."""
    return pd.Series(np.where(total >= buy_at, 1, np.where(total <= sell_at, -1, 0)), index=total.index)


def model_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Continuous features for the ML model. Fear is inverted so higher always means 'calmer'."""
    x = raw[FACTOR_NAMES].copy()
    x["fear_curve"] = 1.0 - x["fear_curve"]
    return x


# Version 2 inputs: still FIVE factor groups, each described by a few columns.
V2_GROUPS = {
    "trend": ["trend", "dist_from_1y_high"],
    "momentum": ["momentum", "ret_21d"],
    "fear": ["fear_curve", "vix_level", "vix_change_5d", "realized_vol_21d"],
    "credit": ["credit"],
    "global_agreement": ["global_agreement"],
}


def model_features_v2(df: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Richer inputs for the stress model. Every column uses data up to the close of the day only."""
    spy = df["spy_close"]
    ret = spy.pct_change()
    x = pd.DataFrame(index=df.index)
    x["trend"] = raw["trend"].reindex(df.index)
    x["dist_from_1y_high"] = spy / spy.rolling(252).max() - 1
    x["momentum"] = raw["momentum"].reindex(df.index)
    x["ret_21d"] = spy / spy.shift(21) - 1
    x["fear_curve"] = 1.0 - raw["fear_curve"].reindex(df.index)
    x["vix_level"] = np.log(df["vix"])
    x["vix_change_5d"] = np.log(df["vix"] / df["vix"].shift(5))
    x["realized_vol_21d"] = ret.rolling(21).std() * np.sqrt(252)
    x["credit"] = raw["credit"].reindex(df.index)
    x["global_agreement"] = raw["global_agreement"].reindex(df.index)
    return x.dropna()
