"""Load and validate the daily dataset (one row per US trading day)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "dataset.csv"
CASH_FILE = ROOT / "data" / "tbill_3m.csv"  # US 3-month Treasury bill rate, % a year (FRED series DTB3)

REQUIRED = [
    "spy_open", "spy_high", "spy_low", "spy_close",
    "acwi_open", "acwi_high", "acwi_low", "acwi_close",
    "acwx", "vix", "vix3m", "hyg", "ief",
]


def load(path: Path = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")
    df = df[REQUIRED].sort_index()
    df["cash_return"] = cash_return(df.index)
    return df


def cash_return(dates: pd.DatetimeIndex) -> pd.Series:
    """Interest earned on cash from the previous close to this one, at the T-bill rate known back then."""
    rate = pd.read_csv(CASH_FILE, parse_dates=["date"]).set_index("date")["tbill_3m_pct"]
    known = rate.reindex(rate.index.union(dates)).ffill().reindex(dates).shift(1).clip(lower=0)
    days = dates.to_series().diff().dt.days
    return (known / 100 * days / 360).fillna(0.0)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems. An empty list means the data passed every check."""
    problems: list[str] = []
    if not df.index.is_monotonic_increasing:
        problems.append("dates are not sorted")
    if df.index.has_duplicates:
        problems.append("duplicate dates")
    if df.isna().any().any():
        problems.append("missing values: " + ", ".join(df.columns[df.isna().any()]))
    if (df.drop(columns="cash_return", errors="ignore") <= 0).any().any():
        problems.append("zero or negative values")
    if (df["spy_high"] < df["spy_low"]).any():
        problems.append("SPY high below low")
    if ((df["spy_close"] > df["spy_high"] * 1.0001) | (df["spy_close"] < df["spy_low"] * 0.9999)).any():
        problems.append("SPY close outside its high-low range")
    gaps = df.index.to_series().diff().dt.days.dropna()
    if gaps.max() > 6:
        problems.append(f"gap of {int(gaps.max())} calendar days between rows")
    daily = df["spy_close"].pct_change().dropna()
    if daily.abs().max() > 0.25:
        problems.append(f"SPY daily move of {daily.abs().max():.1%} looks wrong")
    return problems


def summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "first_date": str(df.index[0].date()),
        "last_date": str(df.index[-1].date()),
        "years": round((df.index[-1] - df.index[0]).days / 365.25, 1),
        "spy_up_day_share": round(float((df["spy_close"].pct_change().dropna() > 0).mean()), 4),
    }


if __name__ == "__main__":
    d = load()
    print(summary(d))
    print(validate(d) or "all data checks passed")
