# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Expected value: what a risky choice is worth on average".

One company: Netflix (NFLX).
Prices: one year of adjusted closes to 10 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/expected-value/expected_value.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("expected-value")


def p(label, value):
    print(f"{label:<70} {value}")


def two_outcomes(r):
    """Probability and average return of an up day and of a down day."""
    up = r > 0
    return up.mean(), r[up].mean(), 1 - up.mean(), r[~up].mean()


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NFLX"]
year = (px / px.shift(1) - 1).dropna() * 100     # daily returns in percent
ten = year.tail(10)                              # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")            # chart labels use the same minus sign as the axis ticks
assert (year != 0).all()                         # every day is an up day or a down day

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
p(f"{day(px.index[-11])}: close (the day before the ten)", f"{px.iloc[-11]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return", f"{px[d]:.2f} / {ten[d]:+.2f}")
p_up, avg_up, p_down, avg_down = two_outcomes(ten)
ev10 = p_up * avg_up + p_down * avg_down
p("up days: number / probability / average return", f"{(ten > 0).sum()} / {p_up:.1f} / {avg_up:+.2f}")
p("down days: number / probability / average return", f"{(ten < 0).sum()} / {p_down:.1f} / {avg_down:+.2f}")
p("probability x average return: up / down", f"{p_up * avg_up:+.2f} / {p_down * avg_down:+.2f}")
p("expected value of one day = the two products added", f"{ev10:+.2f}")
p("plain average of the ten returns", f"{ten.mean():+.2f}")
low, high = ten.idxmin(), ten.idxmax()
p(f"lowest day / highest day of the ten", f"{day(low)} {ten[low]:+.2f} / {day(high)} {ten[high]:+.2f}")
p(f"{day(low)}: return minus the expected value", f"{ten[low] - ev10:+.2f}")
p("days of the ten with a return equal to the expected value (2 decimals)", (ten.round(2) == round(ev10, 2)).sum())
what_if = p_up * 6 + p_down * avg_down
p("what if each up day had gained 6%: 0.2 x 6 + down product", f"{p_up * 6:+.2f} {p_down * avg_down:+.2f} = {what_if:+.2f}")
# The sums the post shows, redone from the digits shown.
assert abs(ev10 - ten.mean()) < 1e-9
assert round(round(p_up, 1) * round(avg_up, 2), 2) == round(p_up * avg_up, 2) == 0.47
assert round(round(p_down, 1) * round(avg_down, 2), 2) == round(p_down * avg_down, 2) == -1.14
assert round(0.47 - 1.14, 2) == round(ev10, 2) and round(1.20 - 1.14, 2) == round(what_if, 2)
assert round(round(ten[low], 2) - round(ev10, 2), 2) == round(ten[low] - ev10, 2)

# ------------------------------------------- a coin with a stated probability ----
print("\n== a made-up coin: win $3 with probability 0.5, lose $2 with probability 0.5 ==")
coin = 0.5 * 3 + 0.5 * -2
p("expected value of one flip, in dollars", f"{coin:+.2f}")
assert coin == 0.50

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
yp_up, yavg_up, yp_down, yavg_down = two_outcomes(year)
ev = year.mean()
p("up days: number / probability / average return", f"{(year > 0).sum()} / {yp_up:.3f} / {yavg_up:+.3f}")
p("down days: number / probability / average return", f"{(year < 0).sum()} / {yp_down:.3f} / {yavg_down:+.3f}")
p("expected value of one day = plain average of the 250 returns", f"{ev:+.3f}")
assert abs(yp_up * yavg_up + yp_down * yavg_down - ev) < 1e-9

# The year cut into runs that do not overlap: 25 runs of ten days, 5 runs of fifty days.
runs = {n: pd.Series(year.values.reshape(-1, n).mean(axis=1), index=year.index[n - 1::n]) for n in (10, 50)}
assert abs(runs[10].iloc[-1] - ev10) < 1e-9          # the last run of ten days is the post's table
for n, avg in runs.items():
    p(f"runs of {n} days: number / lowest average (run ends) / highest (run ends)",
      f"{len(avg)} / {avg.min():+.2f} ({day(avg.idxmin())}) / {avg.max():+.2f} ({day(avg.idxmax())})")
    p(f"runs of {n} days: with an average above zero / below zero", f"{(avg > 0).sum()} / {(avg < 0).sum()}")
p("runs of 250 days: number / average", f"1 / {ev:+.3f}")

print("\n== the centre and the spread ==")
lo, hi = year.idxmin(), year.idxmax()
p("lowest day of the year / highest day", f"{lo:%d %B %Y} {year[lo]:+.2f} / {hi:%d %B %Y} {year[hi]:+.2f}")
far = (year - ev).abs() > 1
p("days more than 1 percentage point from the expected value", f"{far.sum()} of {len(year)}")
p("days with a return from -3% up to +3%", f"{((year >= -3) & (year < 3)).sum()} of {len(year)}")
p("$1,000 held for one day: expected result, 1,000 x expected value", f"{1000 * round(ev, 3) / 100:+.2f}")
assert round(1000 * round(ev, 3) / 100, 2) == round(1000 * ev / 100, 2)

# ------------------------------------------------------------------ charts ----
cs.apply()
ten_runs, fifty_runs = runs[10], runs[50]
fig, ax = plt.subplots(figsize=(8, 5))
ax.vlines(ten_runs.index, ev, ten_runs, color=cs.MAROON, lw=1.2, alpha=0.6)
ax.scatter(ten_runs.index, ten_runs, color=cs.MAROON, s=40, zorder=3, label="average of one run of ten days")
for i, end in enumerate(fifty_runs.index):           # one level line over the fifty days of each run
    first = year.index[i * 50]
    ax.plot([first, end], [fifty_runs[end]] * 2, color=cs.BLUE, lw=2.5, label="average of one run of fifty days" if i == 0 else "_")
ax.axhline(ev, color=cs.GREY, lw=1.5, ls="--", label=minus(f"average of the whole year, {ev:+.3f}"))
cs.note(ax, minus(f"highest, {ten_runs.max():+.2f}"), (ten_runs.idxmax(), ten_runs.max()), (14, 0))
cs.note(ax, minus(f"lowest, {ten_runs.min():+.2f}"), (ten_runs.idxmin(), ten_runs.min()), (-14, -2))
cs.note(ax, minus(f"Table 1's ten days, {ev10:+.2f}"), (ten_runs.index[-1], ev10), (-10, -58))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_ylim(ten_runs.min() - 0.8, ten_runs.max() + 0.4)
ax.set_xlabel("Last day of the run")
ax.set_ylabel("Average daily return of the run (%)")
cs.title(ax, "Netflix's average daily return on ten days, on fifty days and on the year")
ax.legend()
cs.save(fig, OUT / "runs.svg")

fig, ax = plt.subplots(figsize=(8, 5))
edges = np.arange(np.floor(year.min()), np.ceil(year.max()) + 1)        # bars one percentage point wide
counts, _, _ = ax.hist(year, bins=edges, color=cs.GREY)
ax.axvline(ev, color=cs.MAROON, lw=2)
top = counts.max()
ax.annotate(minus(f"expected value, {ev:+.3f}"), (ev, top), xytext=(10, -4), textcoords="offset points", fontsize=9, color=cs.MAROON, va="top")
cs.note(ax, minus(f"lowest day, {year[lo]:+.2f}"), (year[lo], 1), (4, 16))
cs.note(ax, minus(f"{day(low)} 2026, {ten[low]:+.2f}"), (ten[low], 2), (-10, 64))
cs.note(ax, minus(f"highest day, {year[hi]:+.2f}"), (year[hi], 1), (-6, 30))
ax.set_xlim(edges[0] - 0.5, edges[-1] + 0.5)
ax.set_xlabel("Netflix's daily return (%)")
ax.set_ylabel(f"Number of days (of {len(year)})")
cs.title(ax, "Netflix's 250 daily returns, with their expected value")
cs.save(fig, OUT / "spread.svg")
