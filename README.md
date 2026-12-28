# Marketsky: a five-factor trading system for SPY

Marketsky reads the US stock market like the weather. After every trading day it checks five signals and gives one answer, **buy**, **sell** or **stay out**, with the reason. SPY is a fund that tracks the S&P 500.

It was built for the Dumroo Hackathon 2026, Problem 1. It uses historical data only and no real money.

**[Open the live dashboard](https://code-vani.github.io/marketsky/dashboard.html)** | **[Watch the demo video (2:21)](https://www.youtube.com/watch?v=lFBKC5Fwopk)**

![The dashboard on a buy day: a high sun and five balloons, one for each factor](docs/buy.jpg)

## Results

Trading costs are included. "Worst fall" is the largest drop from a previous peak.

| | Marketsky, 2012-2026 | Buy and hold, 2012-2026 | Marketsky, test years 2023-2026 | Buy and hold, test years |
|---|---|---|---|---|
| Return per year | 8.9% | 14.6% | 10.6% | 19.6% |
| Worst fall | **-13.2%** | -33.7% | **-9.1%** | -18.8% |
| Winning trades | 41% | n/a | 44% | n/a |
| Months that reached the 1% target | 80 of 180 | n/a | 22 of 48 | n/a |

**In short:** it earns less than buy and hold, but it falls much less. In the 2020 crash, SPY fell 33.7% from its peak. The system was in cash four trading days after that peak and was down 3.5%.

**Results depend on interest on cash:** idle cash earns the Treasury bill rate. Without it, the return is 6.2% a year over 2012-2026 and 3.6% in the test years. Most of that gap comes from the risk rule, which keeps trades small until losses recover, and interest speeds up that recovery.

![SPY fell 34% at its worst, the system fell 13%](docs/results.jpg)

## How it decides

Each factor votes +1 (for buying), 0 (neutral) or -1 (against).

| Factor | What it checks | Why it is here |
|---|---|---|
| Trend | SPY against its 200-day average | Long falls usually happen below the long-term average |
| Momentum | SPY's 12-month return, skipping the latest month | Markets that rose over the past year have tended to keep rising |
| Fear curve | VIX divided by VIX3M | Short-term fear above longer-term fear is a sign of stress |
| Credit risk | Junk bonds (HYG) against Treasuries (IEF) | Lenders can show worry before share prices do |
| Global agreement (my own) | Are US and non-US stocks both above their trend? | A rise shared by the whole world should be sturdier |

| Total score | Decision |
|---|---|
| +2 or more | Buy |
| -1 to +1 | Stay out, in cash |
| -2 or less | Sell, in cash |

- **Timing:** it decides at the close and trades at the next open, so it never uses tomorrow's prices.
- **Costs:** 0.05% per trade. Cash earns the Treasury bill rate.
- **Risk:** a 5% stop-loss on every trade and no borrowing. Positions shrink as losses get close to 15%, and trading stops for good if 15% is reached. It never was.

## Run it

You need Python 3.12. All the data is included, so nothing is downloaded when it runs.

**Windows**
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py
.venv\Scripts\python make_dashboard.py
.venv\Scripts\python -m unittest discover -s tests
```

**Mac or Linux:** use `.venv/bin/python` in place of `.venv\Scripts\python`.

| Command | What it does |
|---|---|
| `run_all.py` | Runs the full backtest and writes everything to `results/`, in about a minute |
| `make_dashboard.py` | Builds `dashboard.html` |
| `unittest discover -s tests` | Runs 35 tests in about a minute, including one that reproduces all the results |

## The dashboard

[Open it live](https://code-vani.github.io/marketsky/dashboard.html), or download the project and open `dashboard.html` in a browser. It is one file and also works offline.

- **Today's sky:** the mountains are SPY's real price, each balloon is a factor and the sun is the total score. Pick any day since 2012, or press **Play the 2020 crash**.
- **Results:** returns, falls and yearly numbers against buy and hold.
- **Risk:** the loss limit, every month against the target, and every trade with its reason.

![The dashboard on a sell day in March 2020: the sun is setting and four balloons are down](docs/sell.jpg)

## Honest limits

- It does not beat buy and hold on return.
- 13% of 1,000 random strategies did at least as well as the voting rules, so the edge is not statistically clear.
- The test years were not perfectly unseen. Some choices were made after seeing test results, and `REPORT.md` lists them.

## Project files

| File | What is inside |
|---|---|
| [`ONE_PAGE.md`](ONE_PAGE.md) | Design, limits, what was left out and the AI log. **Start here** |
| [`REPORT.md`](REPORT.md) | The full backtest report, including the machine-learning models that were tried |
| `src/factors.py` | The five factors, the votes and the buy and sell thresholds |
| `src/risk.py` | Loss limits, position size and the trade log |
| `src/backtest.py`, `src/data.py`, `src/ml.py` | Backtest, data loading and checks, machine-learning models |
| `results/` | Tables, charts and the trade log written by `run_all.py` |

## Data and credits

- Daily prices from Yahoo Finance, 2 June 2008 to 24 December 2026 (`data/dataset.csv`).
- 3-month Treasury bill rate from FRED, series DTB3 (`data/tbill_3m.csv`).
- The 3D view uses [three.js](https://threejs.org) (MIT licence, copy in `vendor/`).
- AI tools helped build this project. The AI log in [`ONE_PAGE.md`](ONE_PAGE.md) says what they did and what they got wrong.

This is a historical simulation, not financial advice.
