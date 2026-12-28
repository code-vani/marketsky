# Five-factor SPY trading system: one-page summary

**Goal:** decide each day whether to buy, sell or stay out of SPY, lose less than buy-and-hold in bad markets, and report honestly what that costs. Open `dashboard.html` to explore it.

## Design
- **Five factors, one vote each (-1, 0 or +1):** trend, momentum, fear curve (VIX / VIX3M), credit risk (HYG / IEF), and my own factor, global agreement: are US and non-US stocks both above their long-term trend?
- **Decision:** a total of +2 or more is BUY, -2 or less is SELL, anything between is STAY OUT. SELL and STAY OUT both mean cash. Short selling was tested and did worse.
- **Trading:** decide at the close, trade at the next open, pay 0.05% per trade. Cash earns the Treasury bill rate. Every trade is logged with its reason.
- **Risk:** 5% stop-loss, up to 100% of capital with no leverage, positions that shrink as losses approach 15% of the peak, a full stop if 15% is reached, and a 1% monthly target that is tracked only.

## Results (costs included)
| | Rules with limits, 2012-2026 | Buy and hold, 2012-2026 | Rules with limits, test 2023-2026 | Buy and hold, test |
|---|---|---|---|---|
| Return per year | 8.9% | 14.6% | 10.6% | 19.6% |
| Worst fall | -13.2% | -33.7% | -9.1% | -18.8% |
| Win rate | 41% | n/a | 44% | n/a |
| Months at the 1% target | 44% | n/a | 46% | n/a |

## Limits
- It does not beat buy-and-hold on return, and 13% of random strategies with the same exposure scored at least as well as the rules.
- My own factor and momentum each added about 0.4 points of return a year over 2012-2026, but did not help in the test years, so their benefit is small and unproven.
- The test period is not perfectly clean: QuantEdge had already tested four of these factors on 2023-2026, and some choices, including the final 15% rule, were made after seeing test results. `REPORT.md` lists them.

## Left out, and why
- **Options, futures, forex:** they need other data and add leverage and roll costs.
- **Deep learning:** too few market crashes in 18 years of daily data to learn from.
- **Tuned factor weights:** equal weights cannot be overfitted.

## AI log
**Used for** (Claude Code): checking the project against the brief; writing the risk limits, trade log and their tests; splitting up `run_all.py`; building the dashboard; making the demo video (script, computer voice, music); and drafting parts of the report, the factor reasons and this page.
**First version, before this log:** I chose the factors through research, took the market data from Yahoo Finance, added a small ML model to try to improve accuracy, and framed the test cases. It follows my earlier project, QuantEdge, where AI (Claude, plus another assistant for early planning) helped with ideas, code, tests and drafting. The detailed log below starts once this first version was finished.

| What went wrong or was tried (figures before interest on cash) | Changed or rejected |
|---|---|
| The AI's 15% limit restarted from a new peak, so the worst fall still reached -25.5% | Built a strict version that never restarts, and reported both |
| The AI made the strict version the main entry without asking; return fell to 6.2% a year | I had the original rule restored. Once interest on cash was added the gap was small (8.9% against 9.7%), so I chose the strict rule |
| The AI tried holding until SELL (Sharpe fell on 2012-2022) and ML version 2 with limits (no clearer edge, only 12 trades) | Both rejected; the simpler rules stay the main entry |
| The AI put the buy threshold in two files and miscounted trades | One threshold in `factors.py`; only real buys and sells count |
| The report draft said "no overfitting" and "4 of 15" winning years for ML version 2 | Checks showed some overfitting and 3 of 15; both corrected |
