"""Automated tests. Run:  python -m unittest discover -s tests -v   (from the project folder)"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import backtest as bt  # noqa: E402
import data as dd  # noqa: E402
import factors as fx  # noqa: E402
import ml  # noqa: E402
import risk  # noqa: E402

REAL = dd.load()


def synthetic(n=400, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    c = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    o = c * (1 + rng.normal(0, 0.002, n))
    df = pd.DataFrame(index=idx)
    df["spy_open"], df["spy_close"] = o, c
    df["spy_high"], df["spy_low"] = np.maximum(o, c) * 1.002, np.minimum(o, c) * 0.998
    df["acwi_open"], df["acwi_close"], df["acwi_high"], df["acwi_low"] = o, c, df["spy_high"], df["spy_low"]
    df["acwx"] = c * 0.5
    df["vix"], df["vix3m"] = 15.0, 18.0
    df["hyg"], df["ief"] = 50.0, 90.0
    return df


class DataTests(unittest.TestCase):
    def test_real_data_passes_all_checks(self):
        self.assertEqual(dd.validate(REAL), [])

    def test_enough_history(self):
        self.assertGreaterEqual((REAL.index[-1] - REAL.index[0]).days / 365.25, 2.0)

    def test_validation_catches_bad_data(self):
        bad = REAL.copy()
        bad.iloc[10, bad.columns.get_loc("spy_close")] = np.nan
        self.assertTrue(dd.validate(bad))


class FactorTests(unittest.TestCase):
    def test_factors_never_use_future_data(self):
        """Factor values at date T must be identical whether or not later data exists."""
        full = fx.raw_factors(REAL)
        for cut in ("2015-06-30", "2020-03-16", "2024-01-31"):
            part = fx.raw_factors(REAL.loc[:cut])
            common = part.index
            pd.testing.assert_frame_equal(part, full.loc[common], check_exact=False, rtol=1e-9, atol=1e-12)

    def test_trend_on_a_known_series(self):
        df = synthetic(300)
        df["spy_close"] = np.linspace(100, 200, 300)  # steadily rising
        raw = fx.raw_factors(df)
        self.assertTrue((raw["trend"] > 0).all())
        self.assertTrue((fx.scores(raw)["trend"] == 1).all())

    def test_fear_curve_scores(self):
        df = synthetic(300)
        df["vix"], df["vix3m"] = 12.0, 18.0     # ratio 0.67: calm
        self.assertTrue((fx.scores(fx.raw_factors(df))["fear_curve"] == 1).all())
        df["vix"], df["vix3m"] = 30.0, 25.0     # ratio 1.2: stress
        self.assertTrue((fx.scores(fx.raw_factors(df))["fear_curve"] == -1).all())

    def test_total_score_range(self):
        t = fx.total_score(fx.scores(fx.raw_factors(REAL)))
        self.assertTrue(t.between(-5, 5).all())


class FactorV2Tests(unittest.TestCase):
    def test_richer_inputs_never_use_future_data(self):
        full = fx.model_features_v2(REAL, fx.raw_factors(REAL))
        for cut in ("2016-06-30", "2021-03-15"):
            sub = REAL.loc[:cut]
            part = fx.model_features_v2(sub, fx.raw_factors(sub))
            pd.testing.assert_frame_equal(part, full.loc[part.index], check_exact=False, rtol=1e-9, atol=1e-12)

    def test_five_groups_cover_every_column(self):
        cols = set(fx.model_features_v2(REAL, fx.raw_factors(REAL)).columns)
        grouped = {c for g in fx.V2_GROUPS.values() for c in g}
        self.assertEqual(len(fx.V2_GROUPS), 5)
        self.assertEqual(cols, grouped)


class ExposureTests(unittest.TestCase):
    def test_scaled_exposure_endpoints(self):
        p = pd.Series([0.05, 0.20, 0.35, 0.50, 0.90])
        e = ml.exposure_from_prob(p, 0.2, 0.5)
        self.assertEqual(list(e.round(6)), [1.0, 1.0, 0.5, 0.0, 0.0])

    def test_cutting_exposure_is_immediate(self):
        t = pd.Series([1.0, 1.0, 0.0, 0.0])
        self.assertEqual(list(ml.smooth_exposure(t, min_hold=5)), [1.0, 1.0, 0.0, 0.0])

    def test_adding_exposure_waits(self):
        # start flat, ask for 1.0 on the very first day: the first change is allowed, then a cut, then a quick re-entry is held back
        t = pd.Series([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        out = list(ml.smooth_exposure(t, band=0.25, min_hold=3))
        self.assertEqual(out[:3], [1.0, 1.0, 0.0])
        self.assertEqual(out[3:5], [0.0, 0.0])      # re-entry waits for 3 days since the cut on day 2
        self.assertEqual(out[-1], 1.0)

    def test_small_moves_are_ignored(self):
        t = pd.Series([1.0, 0.9, 0.95, 0.85, 1.0])
        self.assertEqual(set(ml.smooth_exposure(t, band=0.25)), {1.0})


class BacktestTests(unittest.TestCase):
    def test_signal_trades_next_open_and_earns_intraday_only(self):
        df = synthetic(50)
        sig = pd.Series(0.0, index=df.index)
        sig.iloc[10] = 1.0                       # decided at the close of day 10 ...
        r = bt.strategy_returns(df, sig, cost=0.0)
        held = r["position"]
        self.assertEqual(held.iloc[:10].abs().sum(), 0)            # nothing held before
        self.assertEqual(held.loc[df.index[11]], 1.0)              # ... held during day 11
        expected_day11 = df["spy_close"].iloc[11] / df["spy_open"].iloc[11] - 1
        self.assertAlmostEqual(r["ret"].loc[df.index[11]], expected_day11, places=12)

    def test_costs_charged_on_every_change(self):
        df = synthetic(50)
        sig = pd.Series(0.0, index=df.index)
        sig.iloc[10] = 1.0
        free = bt.strategy_returns(df, sig, cost=0.0)["ret"]
        paid = bt.strategy_returns(df, sig, cost=0.001)["ret"]
        # one entry and one exit, each 0.1%
        self.assertAlmostEqual((free - paid).sum(), 0.002, places=9)

    def test_always_flat_earns_nothing(self):
        df = synthetic(50)
        r = bt.strategy_returns(df, pd.Series(0.0, index=df.index))["ret"]
        self.assertEqual(r.abs().sum(), 0.0)

    def test_cash_earns_interest_only_when_not_invested(self):
        df = synthetic(50)
        df["cash_return"] = 0.0001
        flat, long = (bt.strategy_returns(df, pd.Series(x, index=df.index), cost=0.0)["ret"] for x in (0.0, 1.0))
        np.testing.assert_allclose(flat, 0.0001)
        np.testing.assert_allclose(long.iloc[1:], bt.buy_and_hold(df).iloc[1:])

    def test_interest_uses_the_rate_already_known(self):
        rate = pd.read_csv(dd.CASH_FILE, parse_dates=["date"]).set_index("date")["tbill_3m_pct"]
        day, before = pd.Timestamp("2024-06-04"), pd.Timestamp("2024-06-03")   # Tuesday, Monday
        self.assertAlmostEqual(REAL["cash_return"][day], rate[before] / 100 / 360)

    def test_max_drawdown_known_case(self):
        ret = pd.Series([0.1, -0.5, 0.2])
        self.assertAlmostEqual(bt.max_drawdown(ret), -0.5, places=9)


def flat_market(n=60, price=100.0):
    """Constant prices and an always-BUY score, so each test can add exactly one event."""
    idx = pd.bdate_range("2020-01-01", periods=n)
    df = pd.DataFrame(price, index=idx, columns=["spy_open", "spy_high", "spy_low", "spy_close"])
    sc = pd.DataFrame(1, index=idx, columns=fx.FACTOR_NAMES)
    return df, sc


class RiskTests(unittest.TestCase):
    def test_without_limits_it_matches_the_main_backtest(self):
        sc = fx.scores(fx.raw_factors(REAL))
        off = risk.Limits(stop_loss=0.99, risk_per_trade=0.99, max_drawdown=0.99, room_per_trade=None)
        daily, _, _ = risk.simulate(REAL, sc, "2012-01-01", off, cost=0.0)
        sig = fx.rules_signal(fx.total_score(sc)).clip(lower=0)
        base = bt.strategy_returns(REAL, sig, cost=0.0)["ret"].loc["2012-01-04":]
        np.testing.assert_allclose(daily["ret"].loc["2012-01-04":], base, atol=1e-10)

    def test_position_size(self):
        self.assertAlmostEqual(risk.Limits(stop_loss=0.05, risk_per_trade=0.02).position_size, 0.4)
        self.assertEqual(risk.Limits(stop_loss=0.05, risk_per_trade=0.20).position_size, 1.0)  # no leverage

    def test_stop_loss_fills_at_the_stop_then_waits(self):
        df, sc = flat_market()
        df.iloc[10, df.columns.get_loc("spy_low")] = 90.0
        _, log, _ = risk.simulate(df, sc, "2020-01-02", cost=0.0)
        self.assertAlmostEqual(log["exit_price"].iloc[0], 95.0)
        self.assertAlmostEqual(log["profit_pct_of_capital"].iloc[0], -5.0)
        self.assertEqual(log["entry_date"].iloc[1], df.index[16].date())   # days 11-15 are spent out

    def test_stop_loss_gap_fills_at_the_open(self):
        df, sc = flat_market()
        df.iloc[10:] = 90.0
        _, log, _ = risk.simulate(df, sc, "2020-01-02", cost=0.0)
        self.assertAlmostEqual(log["exit_price"].iloc[0], 90.0)
        self.assertIn("opened below the stop", log["exit_reason"].iloc[0])

    def test_overall_limit_stops_trading_then_restarts(self):
        df, sc = flat_market()
        df.iloc[10:] = 80.0
        df.iloc[10, df.columns.get_loc("spy_open")] = 100.0
        lim = risk.Limits(stop_loss=0.5, risk_per_trade=0.5, room_per_trade=None)               # stop too far away to matter
        daily, log, halts = risk.simulate(df, sc, "2020-01-02", lim, cost=0.0)
        self.assertEqual(halts, [str(df.index[10].date())])
        self.assertTrue(log["exit_reason"].iloc[0].startswith("OVERALL LIMIT"))
        self.assertEqual(log["exit_date"].iloc[0], df.index[11].date())
        self.assertEqual(daily["position"].loc[df.index[11]:df.index[32]].sum(), 0)
        self.assertEqual(log["entry_date"].iloc[1], df.index[33].date())

    def test_strict_overall_limit_stops_trading_for_good(self):
        df, sc = flat_market()
        df.iloc[10:] = 80.0                                                # opens 20% lower: worse than any stop
        daily, log, halts = risk.simulate(df, sc, "2020-01-02", risk.Limits(room_per_trade=0.5), cost=0.0)
        self.assertEqual(halts, [str(df.index[10].date())])
        self.assertEqual(len(log), 1)
        self.assertEqual(daily["position"].iloc[10:].sum(), 0)

    def test_strict_position_shrinks_near_the_overall_limit(self):
        lim = risk.Limits(room_per_trade=0.5)
        self.assertEqual(lim.size_now(1.0, 1.0), 1.0)
        self.assertAlmostEqual(lim.size_now(0.90, 1.0), (1 - 0.85 / 0.90) * 0.5 / 0.05)
        self.assertEqual(lim.size_now(0.85, 1.0), 0.0)

    def test_strict_repeated_stop_losses_never_reach_the_overall_limit(self):
        df, sc = flat_market(400)
        df["spy_low"] = 90.0                                               # every trade is stopped out
        daily, log, halts = risk.simulate(df, sc, "2020-01-02", risk.Limits(room_per_trade=0.5))
        self.assertGreater(len(log), 50)
        self.assertGreater(bt.max_drawdown(daily["ret"]), -0.15)
        self.assertEqual(halts, [])

    def test_every_real_trade_has_reasons_and_adds_up(self):
        no_interest = REAL.drop(columns="cash_return")                     # interest is earned outside trades
        daily, log, _ = risk.simulate(no_interest, fx.scores(fx.raw_factors(REAL)), "2012-01-01")
        self.assertTrue(log["entry_reason"].str.contains("score").all())
        self.assertTrue(log["exit_reason"].str.len().gt(0).all())
        from_trades = (1 + log["profit_pct_of_capital"] / 100).prod()
        self.assertAlmostEqual(from_trades / (1 + daily["ret"]).prod(), 1.0, places=2)

    def test_monthly_target(self):
        ret = pd.Series([0.02, -0.01], index=pd.to_datetime(["2020-01-15", "2020-02-14"]))
        self.assertEqual(list(risk.monthly_results(ret, 0.01)["target_hit"]), [True, False])


class MLTests(unittest.TestCase):
    def test_stress_label_on_a_known_series(self):
        close = pd.Series([100, 100, 100, 94, 100, 100, 100, 100, 100, 100.0])
        y = ml.make_target(close, horizon=3, kind="stress")
        self.assertEqual(y.iloc[0], 1.0)   # a 6% drop occurs within the next 3 days
        self.assertEqual(y.iloc[3], 0.0)   # nothing like it after
        self.assertTrue(np.isnan(y.iloc[-1]))

    def test_predictions_do_not_depend_on_later_prices(self):
        """Corrupt every price after mid-2012. Predictions before that date must not change."""
        raw = fx.raw_factors(REAL)
        X = fx.model_features(raw)
        cfg = ml.Config("stress", "logreg", 10, 1.0, 0.3)
        base, _, _ = ml.walk_forward(X, REAL["spy_close"], cfg, [2012])
        cut = pd.Timestamp("2012-06-29")
        bad = REAL.copy()
        rng = np.random.default_rng(0)
        mask = bad.index > cut
        for col in bad.columns:
            bad.loc[mask, col] = bad.loc[mask, col].values * rng.uniform(0.5, 1.5, mask.sum())
        Xb = fx.model_features(fx.raw_factors(bad))
        changed, _, _ = ml.walk_forward(Xb, bad["spy_close"], cfg, [2012])
        a, b = base.loc[:cut], changed.loc[:cut]
        pd.testing.assert_series_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)

    def test_training_labels_never_reach_into_the_prediction_year(self):
        """For every year and horizon, the last training label must end before the year starts."""
        idx = REAL.index
        for horizon in (5, 10, 20):
            for year in range(2012, 2027):
                start = pd.Timestamp(f"{year}-01-01")
                train = ml.training_index(idx, start, horizon)
                last_pos = idx.get_loc(train[-1])
                label_end = idx[last_pos + horizon]          # the latest price that label uses
                self.assertLess(label_end, start, f"leak: horizon {horizon}, year {year}")
                self.assertTrue((train < start).all())

    def test_walk_forward_only_predicts_requested_years(self):
        X = fx.model_features(fx.raw_factors(REAL))
        p, _, _ = ml.walk_forward(X, REAL["spy_close"], ml.Config("up", "logreg", 5, 1.0, 0.55), [2015])
        self.assertTrue((p.index.year == 2015).all())


if __name__ == "__main__":
    unittest.main()
