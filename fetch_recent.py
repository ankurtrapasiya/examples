# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance", "pandas"]
# ///
"""Download one year of daily adjusted closes for one post and keep them next to its script, so
the post's numbers never move. The year ends on the last trading day before the post's date, so
a post never shows a price from after it was published.
Run:  uv run examples/fetch_recent.py <post-folder> <post-date YYYY-MM-DD> SPY TSLA [--dividends] [--ohlcv]"""
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

folder, end = sys.argv[1], pd.Timestamp(sys.argv[2])
tickers = [a for a in sys.argv[3:] if not a.startswith("--")]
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

# --dividends: every dividend on record before the post's date, and the year's closes without the dividend adjustment.
if "--dividends" in sys.argv:
    div = pd.concat({t: yf.Ticker(t).dividends.tz_localize(None) for t in tickers}, names=["ticker", "date"]).rename("dividend").reset_index()
    div = div[div.date < end].assign(date=lambda d: d.date.dt.date)[["date", "ticker", "dividend"]]
    div.to_csv(out.with_name("dividends.csv"), index=False)
    quoted = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)["Close"][tickers].dropna().round(4)
    quoted.index.name = "date"
    quoted.to_csv(out.with_name("quoted.csv"))
    print(f"wrote dividends.csv ({len(div)} rows) and quoted.csv; last quoted closes:")
    print(quoted.tail(3))

# --ohlcv: the year's open, high, low, close (without the dividend adjustment) and volume in shares, one row for each day and ticker.
if "--ohlcv" in sys.argv:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)[["Open", "High", "Low", "Close", "Volume"]]
    bars = raw.stack(level=1, future_stack=True).rename_axis(["date", "ticker"]).rename(columns=str.lower).dropna().round(4).reset_index()
    bars.to_csv(out.with_name("ohlcv.csv"), index=False)
    print(f"wrote ohlcv.csv ({len(bars)} rows); last rows:")
    print(bars.tail(3))
