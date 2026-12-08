# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Beta and alpha: how much of the market you carry, and what is left".

One company: Tesla (TSLA) against the market, measured by SPY, a fund that tracks the S&P 500.
Prices: one year of adjusted closes to 5 October 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/beta-is-a-slope/beta.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("beta-is-a-slope")


def p(label, value):
    print(f"{label:<66} {value}")


def line(y, x):
    """Slope, intercept and leftovers of the least-squares line of y on x."""
    beta = y.cov(x) / x.var()
    alpha = y.mean() - beta * x.mean()
    return beta, alpha, y - (alpha + beta * x)


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
year = ((px / px.shift(1) - 1).dropna() * 100).rename(columns={"SPY": "market", "TSLA": "tesla"})
ten = year.tail(10)                  # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
beta10, alpha10, left10 = line(ten.tesla, ten.market)
start = px.index[-11]
p(f"{day(start)}: market close / Tesla close (the day before the ten)", f"{px.SPY[start]:.2f} / {px.TSLA[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: market close, return / Tesla close, return", f"{px.SPY[d]:.2f} {ten.market[d]:+.2f} / {px.TSLA[d]:.2f} {ten.tesla[d]:+.2f}")
for d in ten.index:
    p(f"{day(d)}: alpha + beta x market + leftover = Tesla's return",
      f"{alpha10:+.2f} {beta10 * ten.market[d]:+.2f} {left10[d]:+.2f} = {ten.tesla[d]:+.2f}")
d = ten.index[4]
p(f"{day(d)}: beta x market's return, three decimals", f"{beta10:.3f} x {ten.market[d]:+.3f} = {round(beta10, 3) * round(ten.market[d], 3):+.2f}")
p(f"{day(d)}: Tesla's close the day before / that day / return", f"{px.TSLA[ten.index[3]]:.2f} / {px.TSLA[d]:.2f} / {(round(px.TSLA[d] / px.TSLA[ten.index[3]] - 1, 4)) * 100:+.2f}%")
p(f"{day(d)}: not the market's part = alpha + leftover", f"{ten.tesla[d] - beta10 * ten.market[d]:+.2f} = {alpha10:+.2f} {left10[d]:+.2f}")
p("ten days: beta / alpha (percent a day)", f"{beta10:.2f} / {alpha10:+.2f}")
rho10, ratio10 = ten.tesla.corr(ten.market), ten.tesla.std() / ten.market.std()
p("ten days: correlation x volatility ratio = beta", f"{rho10:.3f} x {ratio10:.3f} = {rho10 * ratio10:.2f}")
p("ten days: beta if the correlation were 0.1, same volatility ratio", f"{0.1 * round(ratio10, 3):.2f}")
p("ten days: the leftovers add up to", f"{abs(left10.sum()):.1f}")
assert abs(left10.sum()) < 1e-9 and abs(rho10 * ratio10 - beta10) < 1e-9

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
beta, alpha, left = line(year.tesla, year.market)
rho, ratio = year.tesla.corr(year.market), year.tesla.std() / year.market.std()
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
p("year: beta / alpha (percent a day)", f"{beta:.2f} / {alpha:+.3f}")
p("year: correlation x volatility ratio = beta", f"{rho:.3f} x {ratio:.3f} = {rho * ratio:.2f}")
p("year: Tesla's average day = alpha + beta x market's average day",
  f"{year.tesla.mean():+.3f} = {alpha:+.3f} + {beta:.2f} x {year.market.mean():+.4f} ({round(beta, 2) * round(year.market.mean(), 4):+.3f})")
p("year: Tesla's average day minus the market's", f"{year.tesla.mean() - year.market.mean():+.3f}")
total = (px.iloc[-1] / px.iloc[0] - 1) * 100
p("year: price change, Tesla / market", f"{total.TSLA:+.1f}% / {total.SPY:+.1f}%")
assert abs(year.tesla.mean() - (alpha + beta * year.market.mean())) < 1e-9

# Beta on every run of ten days in the year, from unrounded returns.
slide = (year.tesla.rolling(10).cov(year.market) / year.market.rolling(10).var()).dropna()
p("ten-day beta through the year: number of windows", len(slide))
p("ten-day beta: lowest (window ends)", f"{slide.min():.2f} ({day(slide.idxmin())})")
p("ten-day beta: highest (window ends)", f"{slide.max():.2f} ({day(slide.idxmax())})")
assert abs(slide.iloc[-1] - beta10) < 1e-9   # the chart's last point is the table's beta
p("ten-day windows with a beta below 1 / above 3", f"{(slide < 1).sum()} / {(slide > 3).sum()}")

# ----------------------------------------------------------------- hedging ----
print("\n== $100 of Tesla hedged with a short position in the market fund ==")
b = round(beta, 2)
for short in [100, 100 * b]:
    p(f"short ${short:.0f}: beta-dollars long / short / left", f"{100 * b:.0f} / {short:.0f} / {100 * b - short:+.0f}")
p("short sized on the ten-day beta / more than the year's beta asks for", f"${100 * round(beta10, 2):.0f} / ${100 * round(beta10, 2) - 100 * b:.0f}")
for d in [ten.index[4], ten.index[8]]:
    tesla, fund = ten.tesla[d], -b * ten.market[d]          # dollars on $100 of Tesla and on the short
    p(f"{day(d)}: Tesla / short of ${100 * b:.0f} / the pair, in dollars", f"{tesla:+.2f} / {fund:+.2f} / {tesla + fund:+.2f}")

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
xs = np.array([ten.market.min() - 0.4, ten.market.max() + 0.4])
ax.scatter(ten.market, ten.tesla, color=cs.MAROON, s=44, zorder=3, label="one day")
ax.plot(xs, alpha10 + beta10 * xs, color=cs.MAROON, lw=2, label=f"fitted line, slope {beta10:.2f}")
ax.plot(xs, xs, color=cs.GREY, lw=1.5, ls="--", label="slope 1: a stock that moves as the market does")
first, last = ten.index[4], ten.index[8]   # the two days the post reads
cs.note(ax, minus(f"{day(first)}: market {ten.market[first]:+.2f}%, Tesla {ten.tesla[first]:+.2f}%"), (ten.market[first], ten.tesla[first]), (20, 8))
cs.note(ax, minus(f"{day(last)}: market {ten.market[last]:+.2f}%, Tesla {ten.tesla[last]:+.2f}%"), (ten.market[last], ten.tesla[last]), (-215, -4))
ax.set_ylim(-5.2, 5.8)
ax.set_xlabel("The market's return that day (%)")
ax.set_ylabel("Tesla's return that day (%)")
cs.title(ax, f"Ten days to {day(ten.index[-1])} 2026: Tesla's return against the market's")
ax.legend()
cs.save(fig, OUT / "ten-days.svg")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(slide.index, slide, color=cs.MAROON, lw=2, label="beta measured on the ten days ending that day")
ax.axhline(beta, color=cs.BLUE, lw=1.5, ls="--", label=f"beta measured on the whole year, {beta:.2f}")
cs.note(ax, f"highest, {slide.max():.2f}", (slide.idxmax(), slide.max()), (12, -2))
cs.note(ax, minus(f"lowest, {slide.min():.2f}"), (slide.idxmin(), slide.min()), (14, 10))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Last day of the run of ten days")
ax.set_ylabel("Tesla's beta against the market")
cs.title(ax, "Tesla's beta on ten days at a time, through the year")
ax.legend()
cs.save(fig, OUT / "ten-day-beta.svg")
