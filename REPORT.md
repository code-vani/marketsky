# A five-factor trading system for SPY: design, backtest and honest results

**Product and market:** SPY (S&P 500 ETF), US. **Data:** daily, 2 June 2008 to 24 December 2026 (4,672 rows, 18.6 years), supplied as `dataset.csv`, plus the 3-month US Treasury bill rate (FRED series DTB3) for interest on cash. All results start in 2012 so that every model has at least 2.5 years of history to learn from.

> This is a study, not financial advice. Past results do not predict future results.

## 1. The short version

| | Buy and hold SPY | **Rules with risk limits (main entry)** | Rules, no limits | ML risk v1 | ML risk v2 (extension) |
|---|---|---|---|---|---|
| Return per year, 2012-2026 | 14.6% | **8.9%** | 9.8% | 13.7% | 12.4% |
| Worst fall from a peak | -33.7% | **-13.2%** | -24.1% | -25.8% | -19.6% |
| Risk-adjusted score (Sharpe) | 0.90 | **1.00** | 0.92 | 0.95 | 0.97 |
| Return per year, test 2023-2026 | 19.6% | **10.6%** | 11.5% | 15.1% | 14.6% |
| Worst fall, test 2023-2026 | -18.8% | **-9.1%** | -11.0% | -25.8% | -19.6% |
| Trades over 15 years | 0 | **203** | 204 | 95 | 46 |
| Share of capital invested, on average | 100% | **65%** | 79% | 96% | 88% |

- **The main entry is the rules system with risk limits.** Every decision can be explained from five votes, and it is the only version with a stop-loss and a 15% overall loss limit, which was never reached (section 6). The ML models are extensions and do not have those limits.
- **No system beats buy-and-hold on return.** All of them give up return to take less risk. Of the ML models, version 2 does that most cleanly: a worst fall of -19.6% against -33.7% for buy-and-hold, and about half the trades of version 1.
- **The Sharpe figures flatter systems that hold cash.** They do not subtract the interest rate. Measured above the Treasury bill rate, the main entry and buy-and-hold both score 0.80 over 2012-2026, and in the test period it is 0.64 against 0.94.
- **Predicting up or down does not work.** That model's out-of-sample AUC was 0.48 in validation and 0.50 in test (0.50 is a coin flip), and it ended up in the market on 96% to 99.7% of days, which is buy-and-hold in disguise.
- **Predicting stress works modestly.** AUC 0.61 in validation and 0.67 in test. The richer inputs in version 2 did **not** improve that (see section 4).
- **My own factor adds little:** about 0.4 points of return a year in the main system over 2012-2026, but nothing in the test years or without risk limits (section 2).

## 2. The five factors

**How the first version was built.** The factors were chosen through research into what tends to move the whole US market. This project follows an earlier one of mine, QuantEdge, which used the same trend, momentum, fear curve and credit factors with a different fifth factor and different rules. The SPY, VIX, VIX3M, HYG and IEF data were downloaded from Yahoo Finance on 27 December 2026, with Cboe as the backup source for the two VIX series. ACWI and ACWX were added for the global agreement factor. A small ML model was then added to try to improve on the rules. It was kept small because time was short and there are few market crashes to learn from. The test cases were framed around the mistakes that most often make a backtest look better than it is: using future data, wrong trade timing and missing costs.

Each factor uses only data known at the close of the day. A unit test proves that adding or removing later data never changes a factor's value.

| # | Factor | What it measures | Score in the rules system |
|---|---|---|---|
| 1 | Trend | SPY vs its 200-day average | +1 above by more than 1%, -1 below by more than 1%, else 0 |
| 2 | Momentum | SPY's return over 12 months, skipping the latest month | +1 if positive, -1 if negative |
| 3 | Fear curve | VIX divided by VIX3M | +1 below 0.90 (calm), -1 above 1.00 (stress), else 0 |
| 4 | Credit risk | Ratio of junk bonds (HYG) to government bonds (IEF) vs its 50-day average | +1 above, -1 below |
| 5 | **Global agreement (my own)** | Are US and non-US stocks (SPY and ACWX) *both* above their 200-day trend? | +1 both up, -1 both down, 0 if they disagree |

**Why these five, and did each one help?** The last column is the rules system's Sharpe over 2012-2026 without that factor. All five together score 0.924, so a lower number means the factor helped. These runs leave out the risk limits, to isolate the factors.

| Factor | Why it was chosen | Sharpe without it | Helped? |
|---|---|---|---|
| Trend | Long falls usually happen below the long-term average, so it is a simple way to avoid staying in a bear market | 0.891 | Yes |
| Momentum | Markets that rose over the past year have tended to keep rising. The latest month is skipped because very recent moves often partly reverse | 0.969 | No, slightly hurt |
| Fear curve | VIX3M is normally above VIX. When VIX rises above it, traders are paying more for protection now than for later, a sign of immediate stress | 0.883 | A little |
| Credit risk | Junk-bond investors lose money when companies struggle to repay, so weakness there can warn of trouble that share prices do not show yet | 0.815 | Yes, the most |
| Global agreement | A rise shared by US and non-US markets should be sturdier than one led by a single region | 0.946 | No, very slightly hurt |

Trend, momentum and global agreement all come from share prices, so they overlap. Fear curve and credit bring information from the options and bond markets. Momentum and global agreement were kept even though they did not help here: dropping them after seeing the results would be tuning on the answer.

**The same check on the main system, with risk limits** (return per year, Sharpe in brackets; the factor's vote is set to 0 and the buy threshold stays at +2). I ran it late, after all design choices were final, and changed nothing because of it.

| Period | All five factors | Without global agreement | Without momentum |
|---|---|---|---|
| 2012-2026 | 8.9% (1.00) | 8.5% (0.95) | 8.5% (0.97) |
| 2012-2022 | 8.3% (0.95) | 7.5% (0.84) | 7.5% (0.86) |
| Test 2023-2026 | 10.6% (1.14) | 11.2% (1.28) | 11.5% (1.29) |
| Worst fall, 2012-2026 | -13.2% | -12.8% | -12.6% |

Both factors helped a little over the whole period, but not in the test years, and the worst fall was slightly deeper with them. I treat the benefit as small and unproven.

**Where the own factor came from:** rallies that only one region joins have tended to be less reliable than ones where the whole world is rising together, and the dataset already held a non-US price series. It uses ACWX (non-US only), not ACWI, because ACWI already contains the US and would double count SPY.

The thresholds were fixed by reasoning and were never tuned on this project's results. They were not chosen blind, though: four of the factors had already been tested in QuantEdge, including on 2023-2026.

In **version 2** of the ML model each factor is described by a few columns, but there are still five groups: trend (+ distance below the 1-year high), momentum (+ 1-month return), fear (curve + VIX level + 5-day VIX change + 21-day realised volatility), credit, and global agreement.

## 3. The systems

**Rules system (main entry, traded with the risk limits in section 6).** Add the five scores (range -5 to +5). A total of +2 or more means BUY, -2 or less means SELL, anything between means STAY OUT. In the main version a SELL means going to cash. A long/short variant was also tested and was worse (Sharpe 0.47, see `results/performance_table.csv`), because shorting a market that mostly rises costs money.

**ML risk system, version 1.** The five factors feed a regularised logistic regression that estimates the chance of a fall of 4% or more within 10 days. At 30% or more, it moves to cash. All or nothing.

**ML risk system, version 2 (three improvements, fixed in advance).**
1. Richer inputs for each factor group (section 2).
2. A scaled position: 100% invested when the stress probability is below 20%, 0% at 50% or above, a straight line between.
3. Steadier trading: change the position only if the target moves by at least 25 points; cutting exposure is allowed at once, adding exposure waits at least 5 days since the last change. Those two numbers were set in advance and not tuned.

**ML direction model (failed, reported anyway).** The same inputs predicting whether SPY is higher in 5 or 20 days.

**How the ML was tuned without cheating**
- Walk-forward only: each year is predicted by a model trained on earlier years.
- Labels look days ahead, so the last days before each prediction year are dropped from training (the "purge"). A unit test proves no training label reaches into the year being predicted.
- Features are scaled using the training window only.
- 36 to 48 settings were tried per model (model type, horizon, penalty strength, thresholds) and chosen on **2012-2022 only**. The 2023-2026 period is the test.
- Settings that were simply "always fully invested" were excluded from the choice.

**Disclosure about the test period.** QuantEdge had already run its final test on 2023-2026 with four of these five factors, so those years were not new when this project started. I also added the stress model after the direction model failed, and the 2023-2026 results for the direction model had already been seen. Version 2 was then designed after seeing version 1's test results. The test period is therefore less clean than it looks, and the version 2 test numbers are likely a little too good. Settings were still chosen on 2012-2022 only.

## 4. How good is the prediction? (accuracy)

| Stress model | Period | Accuracy | Always say "calm" | Balanced accuracy | **AUC** | Lift in the 10% scariest days | Train accuracy |
|---|---|---|---|---|---|---|---|
| v1 | validation | 86.6% | 89.5% | 0.53 | 0.610 | 1.59x | 88.1% |
| v1 | test | 89.3% | 90.4% | 0.49 | 0.667 | 0.95x | 88.3% |
| v2 | validation | 89.0% | 89.5% | 0.52 | 0.610 | 1.52x | 88.3% |
| v2 | test | 90.3% | 90.4% | 0.50 | 0.666 | 1.16x | 88.4% |
| Up/down model | validation | 68.0% | 68.4% | 0.50 | 0.476 | n/a | 69.1% |
| Up/down model | test | 69.2% | 69.2% | 0.50 | 0.505 | n/a | 68.9% |

**How to read this honestly**
- **Accuracy is not a useful measure here.** Stress days are only about 10% of days, so saying "calm" every day is right about 90% of the time. Every model is at or below that line. Version 2's 90.3% is not better than version 1's 89.3%: its cut-off changed, which moves accuracy without changing the model's skill.
- **AUC is the fair measure.** 0.5 is chance. The stress models reach 0.61 to 0.67, which is modest but real. The up/down model is at chance.
- **Lift** asks how much more often stress really followed on the 10% of days the model feared most, compared with a normal day. Version 1 had 1.59x in validation but 0.95x in test (no better than a random day). Version 2 had 1.52x and 1.16x. So in the test period the model's top-decile warnings were barely better than chance, even though the AUC over all days is good.
- **There is some overfitting.** The stress models score a higher AUC on the data they were trained on than on new data: version 1 has 0.71 in training against 0.61 in validation and 0.67 in test, and version 2 has 0.75 against 0.61, then 0.73 against 0.67. Version 2's extra inputs widened the validation gap without improving the result on new data. The up/down model has 0.64 against 0.48, then 0.61 against 0.50, so what it learned did not carry over. Training and validation accuracy are close (about 88% and 89%), but that hides the gap because calm days dominate.
- **Version 2's richer inputs did not raise the AUC** (0.610 against 0.610 in validation, 0.666 against 0.667 in test).

## 5. Tests that check the work

Everything below is reproduced by `python run_all.py` and `python -m unittest discover -s tests` (35 tests).

| Test | Result |
|---|---|
| Data checks (sorted, no gaps or duplicates, no missing values, sane prices) | Pass |
| Factors and the richer inputs never use future data | Pass |
| Predictions before a date do not change when later prices are corrupted | Pass |
| Training labels never reach into the year being predicted | Pass, for horizons 5, 10 and 20 and every year |
| Backtest timing: a signal trades the next open and earns only that day's intraday move | Pass |
| Costs are charged on every position change; scaling and trade-smoothing rules behave as specified | Pass |
| **Costs** (Sharpe of the rules system at 0 / 5 / 10 / 20 basis points) | 0.99 / 0.92 / 0.86 / 0.73 |
| **Signal delay** (extra 0 / 1 / 2 / 5 days) | 0.92 / 0.76 / 0.99 / 0.94. No clean pattern, so I would not read much into it |
| **1,000 random strategies** with the same exposure and trades as the rules system | Ours (0.92) beats the median (0.78) but 13% of random strategies did better. **Not a statistically clear edge** |
| **Stress AUC vs chance** (true labels slid in time) | v1: validation 0.610 (p = 0.015), test 0.667 (p = 0.010). v2: validation 0.610 (p = 0.062, not below 5%), test 0.666 (p = 0.023) |
| **Drop one factor at a time** (rules Sharpe; all five = 0.92) | Without trend 0.89, momentum 0.97, fear curve 0.88, credit 0.82, global agreement 0.95 |
| **Buy threshold** (+1 / +2 / +3 / +4) | Sharpe 0.93 / 0.92 / 0.85 / 0.90; time in market 85% / 79% / 67% / 53% |
| Calendar years where the rules system beat buy-and-hold | 2 of 15 (version 2: 3 of 15) |
| Down years where the system lost less than buy-and-hold | 2 of 2 (version 2: 1 of 2) |

**What each version-2 improvement actually did** (all 2012-2026, same model, only the trading rule changes)

| Step | Return per year | Sharpe | Worst fall | Trades |
|---|---|---|---|---|
| v1: five factors, all-or-nothing | 13.7% | 0.95 | -25.8% | 95 |
| Richer inputs only (same 0.3 cut-off) | 12.0% | 0.86 | -26.7% | 51 |
| + scaled position | 13.4% | 0.96 | -24.2% | 454 |
| + steadier trading (final v2) | 12.4% | 0.97 | **-19.6%** | **46** |

- **Richer inputs alone made it slightly worse.** The extra columns did not carry new information.
- **Scaling the position helped the score but multiplied the trades** (454, because the position changed a little almost every day), which costs money in practice.
- **Steadier trading is what delivered the benefit:** it cut trades from 454 to 46 and the worst fall from -24.2% to -19.6%.

**What the other tests say, in plain words**
- Credit risk and trend help. Momentum slightly *hurts* (the rules score better without it). The fear curve helps a little.
- **Without risk limits, the own factor adds nothing** (0.946 without it vs 0.924 with it). Section 2 shows a small, mixed effect in the main system.
- The rules system's edge over random strategies is not clear. It is a sensible, explainable risk filter, not a proven money-maker.

## 6. Risk limits, win rate and results against targets

These limits are part of the main entry (`src/risk.py`). Their values were set by reasoning, not by trying alternatives.

| Rule | Setting | Why |
|---|---|---|
| Maximum loss per trade | Stop-loss 5% below entry | Wide enough to ignore normal daily moves in SPY |
| Maximum overall loss | 15% below the highest capital reached. If it is hit, trading stops for good | A loss limit should hold for the whole life of the system |
| Position size | A stopped trade may lose at most 5% of capital, and at most half of the loss still allowed before the 15% limit. Never above 100% | Full size when things go well, smaller trades as the limit gets closer |
| After a stop-loss | Stay out for 5 full trading days | Avoids buying straight back into the same fall |
| Profit target | 1% a month, tracked only | Closing trades at the target would cut the few large gains that pay for the many small losses |

**Example of the size rule:** with capital 10% below its peak, 5.6% of it can still be lost before the limit. Half of that is 2.8%, so with a 5% stop the position is 56% of capital.

| Result (costs included) | Validation 2012-2022 | Test 2023-2026 | All 2012-2026 |
|---|---|---|---|
| Return per year | 8.3% | 10.6% | 8.9% |
| Sharpe | 0.95 | 1.14 | 1.00 |
| **Worst fall from a peak** | -12.4% | -9.1% | **-13.2%** |
| Average share of capital invested | 67% | 62% | 65% |
| Closed trades | 77 | 25 | 102 |
| **Win rate** | 40% | 44% | 41% |
| Average win / average loss (% of capital) | +4.6 / -1.0 | +5.4 / -1.3 | +4.8 / -1.1 |
| Worst single trade | -5.1% | -4.1% | -5.1% |
| Average month | 0.70% | 0.87% | 0.74% |
| **Months that reached the 1% target** | 58 of 132 (44%) | 22 of 48 (46%) | 80 of 180 (44%) |

**Is the smaller fall just from holding cash?** Partly. This compares the main entry with always keeping its average share of capital in SPY and the rest in Treasury bills, rebalanced daily without costs. I added this check last and changed nothing because of it.

| | Main entry, 2012-2026 | Always 65% in SPY | Main entry, test 2023-2026 | Always 62% in SPY |
|---|---|---|---|---|
| Return per year | 8.9% | 10.3% | 10.6% | 14.0% |
| Sharpe | 1.00 | 0.96 | 1.14 | 1.42 |
| Worst fall | -13.2% | -23.1% | -9.1% | -11.8% |

Over the whole period the timing cut the worst fall by 10 points for 1.4 points less return a year. In the test years the simple mix had the better balance of return and risk.

**What the overall limit costs**

| Rules system | Return per year, 2012-2026 | Sharpe | Worst fall | Return per year, test |
|---|---|---|---|---|
| No limits | 9.8% | 0.92 | -24.1% | 11.5% |
| First version: pause for 21 days, then restart from a new peak | 9.7% | 0.92 | -23.4% | 11.5% |
| **Main entry: never restart, and shrink positions close to the limit** | 8.9% | 1.00 | **-13.2%** | 10.6% |

- **The 15% limit was never reached.** The closest was -13.2%, in May 2023.
- **Disclosure: this rule was chosen after its results, including the test period, had been seen.** The first version did not do its job, because each restart measured from a new, lower peak and losses added up beyond 15%. The stricter rule was first turned down because it earned only 6.2% a year against 9.3%. Once interest on cash was included, that gap narrowed to 8.9% against 9.7%, and it became the main entry. Its settings were never varied.
- **Its result depends on interest rates.** Interest helps it recover its position size after losses. With no interest it earned about 3 percentage points a year less than the first version.
- **The average month missed the 1% target.** The system still made money with a win rate below 50% because its average win was more than four times its average loss.
- **The stop-loss was hit once in 15 years,** in January 2022. The factor score usually exits first.
- **No limit is a guarantee.** If the market opens far below the stop, the trade fills at that open and can lose more than planned. This did not happen here.

Every trade, with its size and its entry and exit reason, is in `results/trade_log.csv`. Every month against the target is in `results/monthly_vs_target.csv`.

## 7. Where the systems fail

- **They give up return.** In strong markets, being partly in cash costs growth, and the interest earned on cash does not make up for it.
- **Without limits, the rules system's worst fall (-24.1%) was a 16-month slide** from January 2022 to May 2023. It was in cash from September to November 2022 and missed the rebound, was fully invested again in February 2023, then lost 5.4% over February and March 2023 (the banking stress) while buy-and-hold gained 1.1% in those two months.
- **Version 1 was whipsawed in 2025** (-25.8% from 19 February to 21 April, against -18.8% for buy-and-hold).
- **Version 2 in the crash years.** It cut the 2020 crash from -33.7% to -8.8%, and 2022 from -24.5% to -19.4% (calendar-year return -13.8% against -18.2%). It did *not* protect in 2025 (-19.4% against -18.8%) or in 2015-16 (-14.2% against -13.0%). Its worst fall of the whole period was -19.6%, in the same April 2025 episode (peak 6 December 2024).
- **In the 2023-2026 test**, version 2 earned 14.6% a year against 19.6% for buy-and-hold, with about the same worst fall (-19.6% against -18.8%). In that period it gave up return and gained nothing on risk.
- **Beating buy-and-hold in only 3 of 15 years** (version 2) is typical of a system that is sometimes in cash: it loses ground in rising years and gains it back only in the few bad ones.

## 8. What I left out, and why

- **Options, futures and forex.** The brief asks for one product. Options need a pricing model and data I did not have. Futures and forex change the problem (roll costs, leverage, carry).
- **A deep-learning model.** About 4,500 daily rows, with only a handful of real crashes, would be memorised, not learned.
- **Tuned factor weights.** Equal weights cannot be overfitted. The tests show the factors differ in value, but the differences are small relative to the noise.
- **More inputs and more tuning.** The richer inputs did not help, which is a warning that more complexity is not the answer here.
- **Wikipedia page views and other "unusual" data.** The page-views service asks for a contact address in each request, and I did not have one to give it honestly. The factor is also probably late: people look up "market crash" after prices fall.
- **Short selling.** Tested and worse; excluded from the main entry.
- **Taxes and borrowing costs.** Taxes depend on the investor and would hurt a system that trades more than buy-and-hold does.
- **Leverage and volatility targeting.** A natural next step, but it adds more settings to tune.
- **Intraday data, news and fundamentals.** None were supplied, and the brief asks for daily data.
- **ACWI columns and high/low prices** were in the dataset but not used: ACWI duplicates SPY, and daily highs and lows add little to a daily system.

### Two late ideas, tested and rejected

Both were tried after all the results above were known, to see whether the main entry could be improved. Each was run once, with no settings tuned. They were run in a separate copy, before interest on cash was added and while the main entry still used the first version of the overall limit. So `run_all.py` does not reproduce them, and "main entry" in the two tables below means that earlier version.

**1. Hold until SELL.** Buy at +2 and sell only at -2, instead of leaving as soon as the score drops below +2. The condition, set beforehand, was that both return and Sharpe had to improve on 2012-2022. Sharpe fell, so it was rejected and never run on 2023-2026.

| Rules system, 2012-2022 | Main entry | Hold until SELL |
|---|---|---|
| Return per year | 8.7% | 9.1% |
| Sharpe | 0.86 | 0.82 |
| Worst fall | -18.2% | -20.6% |
| Random strategies that did at least as well (without limits) | 8% | 28% |

**2. ML risk v2 as the main entry, with the same risk limits.**

| 2012-2026 | Main entry | v2 with limits | v2 without limits |
|---|---|---|---|
| Return per year | 9.3% | 10.8% | 12.1% |
| Sharpe | 0.88 | 0.90 | 0.95 |
| Worst fall | -25.5% | -20.6% | -19.8% |
| Return per year, test 2023-2026 | 10.7% | 11.6% | 13.8% |
| Worst fall, test 2023-2026 | -11.5% | -17.4% | -19.8% |
| Random strategies that did at least as well | 13% (without limits) | 21% | 6% |
| Complete trades | 102 | 12 | not measured |

With limits, v2 earned somewhat more and had a smaller worst fall over the full period. It was still not chosen: its edge over random strategies was no clearer, 12 complete trades are too few to judge a win rate, and its decisions are harder to explain than five votes. The limits also hurt it, because the stop-loss (7 times) and the overall limit (3 times) took it out before some rebounds.

## 9. How the backtest is run

- A signal at the close of day *t* trades at the **open of day t+1**. The overnight move belongs to the old position, and the intraday move to the new one.
- Each change of position costs 0.05% per unit traded (5 basis points); 0.2% was tested as a stress case.
- Returns use adjusted prices as supplied.
- Cash held overnight earns the 3-month Treasury bill rate known on the previous trading day (`data/tbill_3m.csv`). This was added last, after the other results were known, because leaving it out understated systems that hold cash. It raised the main entry of that time (the first version of the overall limit) from 9.3% to 9.7% a year. The ML settings were chosen without it and did not change.
- Benchmark: buy and hold SPY over the same dates.

## 10. Files

- `run_all.py`: runs everything and writes `results/`
- `make_dashboard.py`: builds `dashboard.html`, three pages with the daily decision, the results, and the risk limits and trades; the 3D view uses three.js (MIT licence, copy in `vendor/`)
- `src/`: `data.py`, `factors.py`, `backtest.py`, `risk.py`, `ml.py`
- `tests/test_all.py`: 33 fast tests; `tests/test_run_all.py`: runs the whole project and checks that it reproduces `results/`; `tests/test_dashboard.py`: checks that the dashboard shows the same numbers
- `results/results.json`, `performance_table.csv`, `trade_log.csv`, `monthly_vs_target.csv`, `yearly_rules_vs_buy_and_hold.csv`, `yearly_ml_v2_vs_buy_and_hold.csv`, `ml_*_validation_search.csv`, and four charts
