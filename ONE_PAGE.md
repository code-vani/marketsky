# Marketsky: a five-factor trading system for SPY

**Goal:** decide each day whether to buy, sell or stay out of SPY, a fund that tracks the S&P 500, and lose less than buy-and-hold in bad markets. [Live dashboard](https://code-vani.github.io/marketsky/dashboard.html), [demo video](https://www.youtube.com/watch?v=lFBKC5Fwopk), [code](https://github.com/code-vani/marketsky).

## Design
Each factor votes -1, 0 or +1:

- **Trend** (SPY against its 200-day average): long falls usually happen below the average.
- **Momentum** (12-month return, skipping the latest month): rising markets have tended to keep rising.
- **Fear curve** (VIX / VIX3M): shows when traders fear trouble now more than later.
- **Credit risk** (junk bonds against Treasuries): lenders can show worry before share prices do.
- **Global agreement, my own factor** (are US and non-US stocks both above their trend?): the idea is that a rise only one region joins is less reliable, and my dataset already held non-US prices.

**Decision:** +2 or more is BUY, -2 or less is SELL, anything between is STAY OUT. SELL and STAY OUT both mean cash. **Trading:** decide at the close, trade at the next open, pay 0.05% per trade, earn the Treasury bill rate on cash, and log the reason for every trade.

**Risk:** a 5% stop-loss with up to 100% invested, so one trade can lose about 5% of the account, or more after a price gap. The worst trade lost 5.1%. Positions shrink as losses near 15% of the peak. At 15%, trading stops and never restarts; this was never reached. The 1% monthly target is tracked only.

## Results (costs included)
| | Marketsky 2012-2026 | Always 65% in SPY | Buy and hold | Marketsky test 2023-2026 | Always 62% in SPY | Buy and hold |
|---|---|---|---|---|---|---|
| Return per year | 8.9% | 10.3% | 14.6% | 10.6% | 14.0% | 19.6% |
| Worst fall | -13.2% | -23.1% | -33.7% | -9.1% | -11.8% | -18.8% |
| Win rate / months at target | 41% / 44% | n/a | n/a | 44% / 46% | n/a | n/a |

Marketsky had 65% of its money in SPY on average (62% in the test years), so "always" shows what simply holding that share would do.

## Limits
- It earns less than buy-and-hold. Against always holding the same share, it cut the worst fall by 10 points over 2012-2026 for 1.4 points less return a year, but in the test years the simple mix had the better balance of return and risk.
- 13% of random strategies matched or beat the voting rules on Sharpe ratio (return per unit of risk).
- My own factor and momentum each added about 0.4 points of return a year over 2012-2026. They did not help in the test years, and without the risk limits (the test shown on the dashboard) they slightly lowered the Sharpe ratio.
- The test years were not perfectly unseen: my earlier project, QuantEdge, had tested four of these factors on them, and some choices, including the 15% rule, came after seeing test results. `REPORT.md` lists them.

## Left out, and why
**Options, futures, forex:** they need other data and add leverage and roll costs. **Deep learning:** too few crashes in 18 years of daily data. **Tuned factor weights:** equal weights leave fewer settings to overfit.

## AI log
**Claude Code helped with** checks against the brief, the risk limits and trade log, tests, the dashboard, the demo video (script, voice, music), and drafts of the report, factor reasons and this page. **Before this log,** I chose the factors through research, sourced the data from Yahoo Finance, added a small ML model and framed the test cases, building on QuantEdge, where AI also helped with ideas, code and drafting.

| What went wrong or was tried (before interest on cash) | What I changed or rejected |
|---|---|
| The AI's 15% limit restarted from a new peak, so the worst fall was still -25.5% | Built a strict version that never restarts, and reported both |
| The AI made the strict version the main entry without asking; return fell to 6.2% | Had it reversed. With interest on cash the gap was small (8.9% against 9.7%), so I then chose the strict rule |
| Holding until SELL, and ML version 2 with limits | Both rejected: a lower Sharpe on 2012-2022, and no clearer edge |
| The AI put the buy threshold in two files and miscounted trades | One threshold in `factors.py`; only real trades count |
| The report draft said "no overfitting" and "4 of 15" winning years for ML version 2 | Checks showed some overfitting and 3 of 15; both corrected |
