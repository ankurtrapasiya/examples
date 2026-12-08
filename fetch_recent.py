# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance", "pandas"]
# ///
"""Download one year of daily adjusted closes for one post and keep them next to its script, so
the post's numbers never move. Run:  uv run examples/fetch_recent.py <post-folder> SPY TSLA"""
import sys
from pathlib import Path
import yfinance as yf

folder, tickers = sys.argv[1], sys.argv[2:]
out = Path(__file__).resolve().parent / folder / "prices.csv"
px = yf.download(tickers, period="1y", auto_adjust=True, progress=False)["Close"][tickers].dropna().round(4)
px.index.name = "date"
px.to_csv(out)
print(f"wrote {out}: {px.shape[0]} days, {px.index[0].date()} to {px.index[-1].date()}")
print(px.tail(12))
