# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Time series: returns are the data, prices are not".

One company: Apple (AAPL). Prices: one year of closes, adjusted for dividends, to 19 October
2026, the last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/time-series-returns-not-prices/time_series.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("time-series-returns-not-prices")


def p(label, value):
    print(f"{label:<74} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["AAPL"]
r = ((px / px.shift(1) - 1).dropna() * 100)      # daily returns in percent
day = lambda d: f"{d.day} {d:%b}"
long = lambda d: f"{d.day} {d:%B %Y}"
minus = lambda s: s.replace("-", "−")            # chart labels use the same minus sign as the axis ticks

# One row per day that has a return: the value and the value one trading day before (lag 1).
year = pd.DataFrame({"close": px, "close_before": px.shift(1), "ret": r, "ret_before": r.shift(1)}).loc[r.index]
ten = year.tail(10)                              # the post's table: the last ten days

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
p(f"{day(px.index[-11])}: close (the day before the ten)", f"{px.iloc[-11]:.2f}")
for d, x in ten.iterrows():
    p(f"{day(d)}: close / close before / return / return before", f"{x.close:.2f} / {x.close_before:.2f} / {x.ret:+.2f} / {x.ret_before:+.2f}")
d = ten.index[4]
p(f"{day(d)}: close before / close / return", f"{ten.close_before[d]:.2f} / {ten.close[d]:.2f} / {(ten.close[d] / ten.close_before[d] - 1) * 100:+.2f}%")
close10 = ten.close.corr(ten.close_before)
ret10 = ten.ret.iloc[1:].corr(ten.ret_before.iloc[1:])      # the first of the ten is the day before, not a pair
p("ten days: lag-1 autocorrelation of the closes (pairs)", f"{close10:+.2f} ({len(ten)})")
p("ten days: lag-1 autocorrelation of the returns (pairs)", f"{ret10:+.2f} ({len(ten) - 1})")
assert abs(close10 - px.tail(11).autocorr(1)) < 1e-9 and abs(ret10 - r.tail(10).autocorr(1)) < 1e-9

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
p("first / last close, number of closes", f"{long(px.index[0])} / {long(px.index[-1])} / {len(px)}")
p("first / last day of returns, number of returns", f"{long(r.index[0])} / {long(r.index[-1])} / {len(r)}")
close_ac, ret_ac = year.close.corr(year.close_before), year.ret.corr(year.ret_before)
p("year: lag-1 autocorrelation of the closes (pairs)", f"{close_ac:.3f} ({year.close_before.notna().sum()})")
p("year: lag-1 autocorrelation of the returns (pairs)", f"{ret_ac:+.3f} ({year.ret_before.notna().sum()})")
assert abs(close_ac - px.autocorr(1)) < 1e-9 and abs(ret_ac - r.autocorr(1)) < 1e-9
big = r.abs().idxmax()
p("largest return in size: day / close before / close / return", f"{long(big)} / {year.close_before[big]:.2f} / {px[big]:.2f} / {r[big]:+.2f}%")
p(f"{day(big)}: return before", f"{year.ret_before[big]:+.2f}%")
p("lowest close (day) / highest close (day)", f"{px.min():.2f} ({long(px.idxmin())}) / {px.max():.2f} ({long(px.idxmax())})")
p("highest close above the lowest", f"{(px.max() / px.min() - 1) * 100:.1f}%")
sd_luck = 1 / np.sqrt(len(r))                    # for independent returns: variance 1/T
p("standard deviation of the autocorrelation for independent days, 1/sqrt(250)", f"{sd_luck:.3f}")
p("the returns' autocorrelation in those standard deviations", f"{round(ret_ac, 3) / round(sd_luck, 3):.1f}")

# --------------------------------------------------------------- two halves ----
print("\n== two halves of the year ==")
half = len(year) // 2
parts = {"first half": year.iloc[:half], "second half": year.iloc[half:], "the year": year}
for name, x in parts.items():
    p(f"{name}: {day(x.index[0])} {x.index[0].year} to {day(x.index[-1])} {x.index[-1].year}, days", len(x))
    p(f"{name}: mean close / mean return / volatility (% a day)", f"{x.close.mean():.2f} / {x.ret.mean():+.2f} / {x.ret.std():.2f}")
a, b = parts["first half"], parts["second half"]
p("mean close: second half minus first half", f"{round(b.close.mean(), 2) - round(a.close.mean(), 2):.2f}")
assert len(a) == len(b) and abs((a.close.mean() + b.close.mean()) / 2 - year.close.mean()) < 1e-9

# ---------------------------------------------------------- rolling windows ----
print("\n== a 3-day mean of the returns of the ten days, trailing and centred ==")
trail3, centre3 = ten.ret.rolling(3).mean(), ten.ret.rolling(3, center=True).mean()
shown = ten.ret.round(2)
for i in (2, 3, 4):
    d = ten.index[i]
    p(f"{day(d)}: return / trailing mean / centred mean", f"{ten.ret[d]:+.2f} / {trail3[d]:+.2f} / {centre3[d]:+.2f}")
    p(f"{day(d)}: trailing mean from the returns as shown", f"({shown.iloc[i - 2]:+.2f} {shown.iloc[i - 1]:+.2f} {shown.iloc[i]:+.2f}) / 3 = {shown.iloc[i - 2:i + 1].sum() / 3:+.2f}")
    p(f"{day(d)}: centred mean from the returns as shown", f"({shown.iloc[i - 1]:+.2f} {shown.iloc[i]:+.2f} {shown.iloc[i + 1]:+.2f}) / 3 = {shown.iloc[i - 1:i + 2].sum() / 3:+.2f}")
    # the sums the post shows redo from the digits shown
    assert round(shown.iloc[i - 2:i + 1].sum() / 3, 2) == round(trail3[d], 2) and round(shown.iloc[i - 1:i + 2].sum() / 3, 2) == round(centre3[d], 2)
# the centred column is the trailing column one row later
assert np.allclose(centre3.dropna().values, trail3.shift(-1).dropna().values)

print("\n== the volatility of 20 daily returns through the year, trailing and centred ==")
vol = r.std()
trail = r.rolling(20).std().dropna()             # the day and the 19 days before it
centre = r.rolling(20, center=True).std().dropna()   # 10 days before, the day and 9 days after
p("year: volatility (% a day)", f"{vol:.2f}")
p("trailing windows", len(trail))
p("trailing: lowest (window ends)", f"{trail.min():.2f} ({long(trail.idxmin())})")
p("trailing: highest (window ends)", f"{trail.max():.2f} ({long(trail.idxmax())})")
# the centred value of a day is the trailing value of 9 trading days later
assert np.allclose(centre.values, trail.values) and all(r.index.get_loc(t) - r.index.get_loc(c) == 9 for c, t in zip(centre.index, trail.index))
fall = pd.Timestamp("2026-06-25")
before = r.index[r.index.get_loc(fall) - 1]
early = r.index[r.index.get_loc(fall) - 9]
p(f"{day(fall)}: return", f"{r[fall]:+.2f}%")
p(f"trailing volatility on {day(before)} / on {day(fall)}", f"{trail[before]:.2f} / {trail[fall]:.2f}")
p(f"centred volatility on {day(r.index[r.index.get_loc(early) - 1])} / on {day(early)}", f"{centre[r.index[r.index.get_loc(early) - 1]]:.2f} / {centre[early]:.2f}")
p(f"trading days from {day(early)} to {day(fall)}", r.index.get_loc(fall) - r.index.get_loc(early))
p("centred: highest (day it is placed on)", f"{centre.max():.2f} ({long(centre.idxmax())})")

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10.4))
lim = np.array([px.min() - 6, px.max() + 6])
ax1.plot(lim, lim, color=cs.GREY, lw=1.5, ls="--", label="a close equal to the close of the day before")
ax1.scatter(year.close_before, year.close, color=cs.MAROON, s=14, alpha=0.75, zorder=3, label=f"one trading day ({len(year)} days, correlation {close_ac:.3f})")
cs.note(ax1, minus(f"{day(big)} 2026: {px[big]:.2f} after {year.close_before[big]:.2f},\na return of {r[big]:+.2f}%"), (year.close_before[big], px[big]), (-6, -66))
ax1.set_xlabel("Apple's close on the day before ($)")
ax1.set_ylabel("Apple's close on the day ($)")
cs.title(ax1, "Apple's close against the close of the day before", 1)
ax1.legend()
pairs = year.dropna()
ax2.axhline(0, color=cs.GREY, lw=1, ls="--", label="_")
ax2.axvline(0, color=cs.GREY, lw=1, ls="--", label="_")
ax2.scatter(pairs.ret_before, pairs.ret, color=cs.MAROON, s=14, alpha=0.75, zorder=3, label=f"one trading day ({len(pairs)} days, correlation {ret_ac:+.3f})")
cs.note(ax2, minus(f"{day(big)} 2026: {r[big]:+.2f}%\nafter {year.ret_before[big]:+.2f}%"), (year.ret_before[big], r[big]), (-30, 14))
ax2.set_xlabel("Apple's return on the day before (%)")
ax2.set_ylabel("Apple's return on the day (%)")
cs.title(ax2, "Apple's return against the return of the day before", 2)
ax2.legend()
cs.save(fig, OUT / "close-and-return.svg")

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.plot(trail.index, trail, color=cs.MAROON, lw=2, label="trailing window: the day and the 19 days before it")
ax.plot(centre.index, centre, color=cs.BLUE, lw=1.5, label="centred window: 10 days before, the day and 9 days after")
ax.axhline(vol, color=cs.GREY, lw=1.5, ls="--", label=f"volatility of the whole year, {vol:.2f}")
cs.note(ax, f"lowest, {trail.min():.2f}", (trail.idxmin(), trail.min()), (16, -4))
cs.note(ax, f"highest, {trail.max():.2f}", (trail.idxmax(), trail.max()), (16, 8))
cs.note(ax, minus(f"{day(fall)}: a return of {r[fall]:+.2f}%.\nThe trailing line rises that day,\nthe centred line on {day(early)}."), (fall, trail[fall]), (0, -128))
ax.set_ylim(0, 3.0)
ax.set_xlim(right=r.index[-1])                   # no tick after the last day of the data
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Day the volatility is placed on")
ax.set_ylabel("Volatility of 20 daily returns (% a day)")
cs.title(ax, "Apple's volatility on 20 days at a time, with a trailing and a centred window")
ax.legend()
cs.save(fig, OUT / "rolling-volatility.svg")
