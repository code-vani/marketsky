"""Walk-forward machine-learning model with a small, honest hyperparameter search.

Rules that stop it from cheating:
  * Training only ever uses PAST data. Each year is predicted by a model trained on all earlier years.
  * Labels look h days ahead, so the last h days before a prediction year are purged
    (their labels would overlap the year we are predicting).
  * Features are standardised with the training window's mean and spread only.
  * Hyperparameters are chosen on 2012-2022 only. 2023 onward is never used to choose them.
    (Version 2 was designed after version 1's test results were seen; REPORT.md discloses this.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

VALIDATION_YEARS = list(range(2012, 2023))   # used to choose settings
TEST_YEARS = list(range(2023, 2027))         # never used to choose settings


@dataclass(frozen=True)
class Config:
    kind: str           # "up": predict that SPY is higher in `horizon` days. "stress": predict a drop of 4%+ within `horizon` days.
    model: str          # "logreg" or "gbm"
    horizon: int        # days ahead the model predicts
    strength: float     # logreg: C (smaller = stronger penalty). gbm: number of boosting rounds.
    cut: float          # "up": buy when probability >= cut.  "stress": stay out when probability >= cut.
    lo: float = 0.0     # "stress" only. If > 0: hold 100% below `lo`, 0% above `cut`, a straight line between.

    def label(self) -> str:
        rule = f"buy>={self.cut}" if self.kind == "up" else (f"out>={self.cut}" if self.lo == 0 else f"scale {self.lo}-{self.cut}")
        return f"{self.kind}|{self.model}|h={self.horizon}|{'C' if self.model == 'logreg' else 'iters'}={self.strength}|{rule}"


STRESS_DROP = -0.04  # a "stress event" is a fall of 4% or more from today's close within the horizon


def make_target(close: pd.Series, horizon: int, kind: str = "up") -> pd.Series:
    if kind == "up":
        fwd = close.shift(-horizon) / close - 1
        y = (fwd > 0).astype(float)
        y[fwd.isna()] = np.nan
        return y
    # lowest close over the next `horizon` days (days t+1 .. t+horizon), relative to today
    low = close.iloc[::-1].rolling(horizon, min_periods=horizon).min().iloc[::-1].shift(-1)
    dd = low / close - 1
    y = (dd <= STRESS_DROP).astype(float)
    y[dd.isna()] = np.nan
    return y


def _build(cfg: Config):
    if cfg.model == "logreg":
        return LogisticRegression(C=cfg.strength, max_iter=1000)
    return HistGradientBoostingClassifier(max_depth=2, max_iter=int(cfg.strength), learning_rate=0.05,
                                          l2_regularization=1.0, min_samples_leaf=40, random_state=0)


def training_index(index: pd.DatetimeIndex, start: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Rows a model may train on before predicting the year starting at `start`.

    A row's label looks `horizon` trading days ahead, so the last `horizon` rows before `start`
    are dropped (purged): their labels would reach into the year being predicted.
    """
    past = index[index < start]
    return past[: max(len(past) - horizon, 0)]


def walk_forward(X: pd.DataFrame, close: pd.Series, cfg: Config, years: list[int]):
    """Return (out_of_sample probabilities, per-year in-sample accuracy and AUC, labels for every row)."""
    y_all = make_target(close, cfg.horizon, cfg.kind).reindex(X.index)
    probs, train_fit = [], {}
    for yr in years:
        start = pd.Timestamp(f"{yr}-01-01")
        end = pd.Timestamp(f"{yr}-12-31")
        # purge: drop training rows whose label window reaches into the prediction year
        past = training_index(X.index, start, cfg.horizon)
        test_idx = X.index[(X.index >= start) & (X.index <= end)]
        if len(past) < 500 or len(test_idx) == 0:
            continue
        ytr = y_all.loc[past].dropna()
        xtr = X.loc[ytr.index]
        scaler = StandardScaler().fit(xtr)
        model = _build(cfg).fit(scaler.transform(xtr), ytr.values)
        in_sample = scaler.transform(xtr)
        train_fit[yr] = {"accuracy": float((model.predict(in_sample) == ytr.values).mean()),
                         "auc": float(roc_auc_score(ytr.values, model.predict_proba(in_sample)[:, 1]))}
        p = model.predict_proba(scaler.transform(X.loc[test_idx]))[:, 1]
        probs.append(pd.Series(p, index=test_idx))
    return (pd.concat(probs) if probs else pd.Series(dtype=float)), train_fit, y_all


def cls_cutoff(cfg: Config) -> float:
    return 0.5 if cfg.kind == "up" else cfg.cut


def _top_decile(p: pd.Series, y: pd.Series) -> dict:
    """How often stress really happened on the 10% of days the model feared most (vs the overall rate)."""
    thr = p.quantile(0.9)
    top = y[p >= thr]
    base = float(y.mean())
    rate = float(top.mean()) if len(top) else float("nan")
    return {"top_decile_event_rate": round(rate, 4), "lift_in_top_decile": round(rate / base, 2) if base > 0 else None}


def classification_report(prob: pd.Series, y: pd.Series, train_fit: dict, cutoff: float = 0.5) -> dict:
    y = y.reindex(prob.index).dropna()
    p = prob.reindex(y.index)
    pred = (p >= cutoff).astype(float)
    base = float(max(y.mean(), 1 - y.mean()))
    return {
        "n": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "baseline_accuracy_always_majority": round(base, 4),
        "event_rate": round(float(y.mean()), 4),
        **_top_decile(p, y),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4) if y.nunique() > 1 else None,
        "mean_train_accuracy": round(float(np.mean([f["accuracy"] for f in train_fit.values()])), 4) if train_fit else None,
        "mean_train_auc": round(float(np.mean([f["auc"] for f in train_fit.values()])), 4) if train_fit else None,
    }


EXIT_BAND, MIN_HOLD = 0.25, 5   # fixed in advance, not tuned


def exposure_from_prob(prob: pd.Series, lo: float, hi: float) -> pd.Series:
    """100% invested when the stress probability is below `lo`, 0% at or above `hi`, linear in between."""
    return ((hi - prob) / (hi - lo)).clip(0.0, 1.0)


def smooth_exposure(target: pd.Series, band: float = EXIT_BAND, min_hold: int = MIN_HOLD) -> pd.Series:
    """Trade less. Change the position only if the target moved by at least `band`.
    Cutting exposure is always allowed at once; adding exposure waits `min_hold` days since the last change."""
    cur, last_change = 0.0, -10**9
    out = []
    for i, t in enumerate(target.values):
        if t < cur and cur - t >= band:
            cur, last_change = float(t), i
        elif t > cur and t - cur >= band and i - last_change >= min_hold:
            cur, last_change = float(t), i
        out.append(cur)
    return pd.Series(out, index=target.index)


def to_signal(prob: pd.Series, cfg: Config) -> pd.Series:
    """Position decided at each close: 0 to 1 (long or cash)."""
    if cfg.kind == "up":
        return pd.Series(np.where(prob >= cfg.cut, 1, 0), index=prob.index)
    if cfg.lo > 0:
        return smooth_exposure(exposure_from_prob(prob, cfg.lo, cfg.cut))
    return pd.Series(np.where(prob < cfg.cut, 1, 0), index=prob.index)


def grid(kind: str, scaled: bool = False) -> list[Config]:
    out = []
    if scaled:
        for h in (10, 20):
            for lo, hi in ((0.10, 0.30), (0.10, 0.40), (0.20, 0.40), (0.20, 0.50)):
                for c in (0.01, 0.1, 1.0, 10.0):
                    out.append(Config("stress", "logreg", h, c, hi, lo))
                for it in (50, 100):
                    out.append(Config("stress", "gbm", h, float(it), hi, lo))
        return out
    horizons = (5, 20) if kind == "up" else (10, 20)
    cuts = (0.55, 0.60, 0.65) if kind == "up" else (0.20, 0.30, 0.40)
    for h in horizons:
        for cut in cuts:
            for c in (0.01, 0.1, 1.0, 10.0):
                out.append(Config(kind, "logreg", h, c, cut))
            for it in (50, 100):
                out.append(Config(kind, "gbm", h, float(it), cut))
    return out
