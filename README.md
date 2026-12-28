# Five-factor SPY trading system

Read `ONE_PAGE.md` first (design, limits, what was left out, AI log), then `REPORT.md` (full results and tests).

## Run it
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py                      # about a minute; writes everything to results/
.venv\Scripts\python make_dashboard.py               # writes dashboard.html; open it in a browser
.venv\Scripts\python -m unittest discover -s tests   # 35 tests, about a minute
```
Data: `data/dataset.csv` (daily, 2008-06-02 to 2026-12-24) and `data/tbill_3m.csv` (3-month Treasury bill rate, FRED series DTB3). Market prices come from Yahoo Finance. Nothing is downloaded when you run it.
