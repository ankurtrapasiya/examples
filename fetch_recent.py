# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance", "pandas"]
# ///
"""Download one year of daily adjusted closes for one post and keep them next to its script, so
the post's numbers never move. The year ends on the last trading day before the post's date, so
a post never shows a price from after it was published.
Run:  uv run examples/fetch_recent.py <post-folder> <post-date YYYY-MM-DD> SPY TSLA"""
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

folder, end, tickers = sys.argv[1], pd.Timestamp(sys.argv[2]), sys.argv[3:]
out = Path(__file__).resolve().parent / folder / "prices.csv"
px = yf.download(tickers, start=end - pd.DateOffset(years=1), end=end, auto_adjust=True, progress=False)["Close"][tickers].dropna().round(4)
px.index.name = "date"
px.to_csv(out)
print(f"wrote {out}: {px.shape[0]} days, {px.index[0].date()} to {px.index[-1].date()}")
print(px.tail(12))

# A share split inside the year is kept too: the closes before it are divided by its ratio.
start = end - pd.DateOffset(years=1)
rows = [(d.date(), t, ratio) for t in tickers for d, ratio in yf.Ticker(t).splits.tz_localize(None).items() if start <= d < end]
if rows:
    pd.DataFrame(rows, columns=["date", "ticker", "ratio"]).to_csv(out.with_name("splits.csv"), index=False)
    print(f"wrote splits.csv: {rows}")
