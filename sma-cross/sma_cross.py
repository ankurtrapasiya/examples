# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "The SMA cross: two averages, and the day they swap places".

One company: Google (GOOGL). Prices: one year of adjusted closes to 23 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Indicators only: the script finds the days two simple moving averages cross; it runs no trading rule.
Run:  uv run examples/sma-cross/sma_cross.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("sma-cross")


def p(label, value):
    print(f"{label:<70} {value}")


def crosses(short, long):
    """The days the short average moved to the other side of the long one: +1 up, -1 down."""
    side = np.sign(short - long).dropna()
    change = side.diff().fillna(0)
    return side[change != 0]


def tdays(a, b):
    """Trading days from day a to day b."""
    return px.index.get_loc(b) - px.index.get_loc(a)


day = lambda d: f"{d.day} {d:%b}"
pct = lambda a, b: (b / a - 1) * 100

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True)["GOOGL"].round(2)
avg = {n: px.rolling(n).mean() for n in (5, 10, 20, 50, 200)}
p("first / last day / number of days", f"{px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y} / {len(px)}")

# ------------------------------------------------------ the 10/50 pair ----
print("\n== the 10-day and 50-day averages ==")
x10 = crosses(avg[10], avg[50])
up = x10[(x10 > 0) & (x10.index >= "2026-04-01")].index[0]      # the upward cross after the spring low
down = x10[(x10 < 0) & (x10.index < up)].index[-1]              # the downward cross before it
high = px["2026-01-01":down].idxmax()                           # the highest close of 2026 before that cross
low = px[down:up].idxmin()                                      # the lowest close between the two crosses
p("highest close of 2026 before the downward cross", f"{day(high)} {px[high]:.2f}")
p("lowest close between the two crosses", f"{day(low)} {px[low]:.2f}")
p("lowest close of 2026 to the last day", f"{day(px['2026'].idxmin())} {px['2026'].min():.2f}")
assert px["2026"].idxmin() == low

print("\n-- Table 1: the low to the upward cross --")
rows = px[low:up].index
for d in rows:
    a10, a50 = round(avg[10][d], 2), round(avg[50][d], 2)    # the gap from the averages as shown
    assert np.sign(a10 - a50) == np.sign(avg[10][d] - avg[50][d])
    p(f"{day(d)}: close / 10-day / 50-day / gap", f"{px[d]:.2f} / {a10:.2f} / {a50:.2f} / {a10 - a50:+.2f}")
ten = px[rows[1:]]
assert len(ten) == 10 and len(rows) == 11
p(f"{day(up)}: the ten closes in the 10-day window add up to", f"{ten.sum():.2f}")
p(f"{day(up)}: 10-day average = sum / 10", f"{ten.sum() / 10:.3f}")
assert abs(ten.sum() / 10 - avg[10][up]) < 1e-9
prev = rows[-2]
p(f"{day(up)}: close in / close out (the low) / (in - out) / 10", f"{px[up]:.2f} / {px[low]:.2f} / {(px[up] - px[low]) / 10:.3f}")
p(f"{day(prev)} to {day(up)}: the 10-day average rose by", f"{avg[10][up] - avg[10][prev]:.3f}")
assert abs((px[up] - px[low]) / 10 - (avg[10][up] - avg[10][prev])) < 1e-9
p("trading days from the low to the upward cross", tdays(low, up))
p("close on the upward cross: above the low by", f"{pct(px[low], px[up]):+.1f}%")
p("trading days from the high to the downward cross", tdays(high, down))
p("close on the downward cross / below the high by", f"{px[down]:.2f} / {pct(px[high], px[down]):+.1f}%")

# when each average itself turned, after the low
rise = lambda s: s[low:][s[low:].diff() > 0].index[0]
for n in (10, 50):
    d = rise(avg[n])
    p(f"{n}-day average: first day it rose after the low / trading days after", f"{day(d)} / {tdays(low, d)}")
p("the 50-day average on the low / on the upward cross", f"{avg[50][low]:.2f} / {avg[50][up]:.2f}")
p("the lowest 10-day average after the low", f"{day(avg[10][low:up].idxmin())} {avg[10][low:up].min():.2f}")

# ------------------------------------------- the faster pair, same turns ----
print("\n== Table 2: the same two turns, two pairs ==")
x5 = crosses(avg[5], avg[20])
for name, x in [("5 and 20", x5), ("10 and 50", x10)]:
    d_dn = x[(x < 0) & (x.index > high)].index[0]
    d_up = x[(x > 0) & (x.index > low)].index[0]
    p(f"{name}: down cross / days after high / close / move from high",
      f"{day(d_dn)} / {tdays(high, d_dn)} / {px[d_dn]:.2f} / {pct(px[high], px[d_dn]):+.1f}%")
    p(f"{name}: up cross / days after low / close / move from low",
      f"{day(d_up)} / {tdays(low, d_up)} / {px[d_up]:.2f} / {pct(px[low], px[d_up]):+.1f}%")

# ------------------------------------------------- how often each pair crosses ----
print("\n== crosses on the days both pairs have a value ==")
start = avg[50].first_valid_index()                 # the first day of a 50-day average
first = px.index[px.index.get_loc(start) + 1]       # a cross needs the day before as well
p("first day a 50-day average exists / first day a cross can be counted", f"{start:%d %B %Y} / {first:%d %B %Y}")
p("trading days counted", len(px[first:]))
for name, x in [("5 and 20", x5[first:]), ("10 and 50", x10[first:])]:
    gaps = pd.Series([tdays(a, b) for a, b in zip(x.index[:-1], x.index[1:])])
    p(f"{name}: crosses / undone within 10 trading days", f"{len(x)} / {(gaps <= 10).sum()}")
assert x10[first:].index.equals(x10.index)          # every 10/50 cross is inside the counted days
for d, s in x10.items():
    p(f"10 and 50: {'up' if s > 0 else 'down'} cross", f"{day(d)} {d.year}, close {px[d]:.2f}")
late = x10["2026-08-01":]
p("10 and 50: crosses from 1 August to the last day", len(late))
undone = [a for a, b in zip(x10.index[:-1], x10.index[1:]) if tdays(a, b) <= 10]
p("10 and 50: crosses undone within 10 trading days, dates", ", ".join(day(d) for d in undone))

# ----------------------------------------------------------- 50 and 200 ----
print("\n== 50 and 200 ==")
p("first day a 200-day average exists", f"{avg[200].first_valid_index():%d %B %Y}")
p("crosses of the 50-day and 200-day averages", len(crosses(avg[50], avg[200])))

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
w = slice("2026-01-26", "2026-04-30")
ax.plot(px[w].index, px[w], color=cs.GREY, lw=1.2, label="Google's close")
ax.plot(avg[10][w].index, avg[10][w], color=cs.MAROON, lw=2, label="10-day average")
ax.plot(avg[50][w].index, avg[50][w], color=cs.BLUE, lw=2, label="50-day average")
cs.note(ax, f"high, {day(high)}: {px[high]:.2f}", (high, px[high]), (12, 6))
cs.note(ax, f"downward cross, {day(down)}\n{tdays(high, down)} trading days after the high", (down, avg[10][down]), (14, -80))
cs.note(ax, f"low, {day(low)}: {px[low]:.2f}", (low, px[low]), (-14, -4))
cs.note(ax, f"upward cross, {day(up)}\n{tdays(low, up)} trading days after the low", (up, avg[10][up]), (14, -38))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
ax.set_xlabel("Trading day (2026)")
ax.set_ylabel("Price (dollars)")
cs.title(ax, "Google's two averages cross after the high and after the low")
ax.legend()
cs.save(fig, OUT / "turns-and-crosses.svg")

fig, ax = plt.subplots(figsize=(8, 5))
w = slice(start, None)
ax.plot(px[w].index, px[w], color=cs.GREY, lw=1.0, label="Google's close")
ax.plot(avg[10][w].index, avg[10][w], color=cs.MAROON, lw=1.8, label="10-day average")
ax.plot(avg[50][w].index, avg[50][w], color=cs.BLUE, lw=1.8, label="50-day average")
ax.scatter(x10.index, avg[10][x10.index], color=cs.AMBER, s=40, zorder=4, label="a cross of the two averages")
cs.note(ax, f"{len(late)} crosses from 1 August", (late.index[0], avg[10][late.index[0]]), (30, -120), dot=False)
# the four crosses undone within ten trading days, named in the text
for d, off in zip(undone, [(-30, -95), (-14, 30), (0, -62), (0, 30)]):
    cs.note(ax, day(d), (d, avg[10][d]), off, dot=False)
ax.set_xlim(px[w].index[0], px.index[-1])   # stop at the last close, 23 October 2026
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_xlabel("Trading day (2026)")
ax.set_ylabel("Price (dollars)")
cs.title(ax, "Every cross of Google's 10-day and 50-day averages, January to October 2026")
ax.legend()
cs.save(fig, OUT / "every-cross.svg")
