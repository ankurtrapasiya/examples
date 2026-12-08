# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "AI in the investment process: a tool inside a process, not
the process".

One company: Morgan Stanley (MS). Prices: one year of adjusted closes to 27 November 2026, the
last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.

The model is one straight line, fitted once with numpy's polyfit on the first six months: the
day's return against the return of the day before. Its forecasts for the last six months, days it
was not fitted on, go through three processes:
  A. all the money in the shares on a day whose forecast is above zero, in cash otherwise
  B. a position limit of 40%: as A with 40% of the money, the other 60% in cash on every day
  C. as B, and all in cash on a day when 3 or fewer of the model's last 10 days were winning days
Run:  uv run examples/ai-in-the-investment-process/model_inside_process.py
"""
import sys
from math import comb
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("ai-in-the-investment-process")
FIT_END = "2026-05-29"   # the line is fitted on the days up to here and used on the days after
LIMIT = 0.40             # position limit: the largest share of the money the shares may hold
WINDOW, FEW = 10, 3      # switch-off rule: FEW or fewer winning days in the model's last WINDOW days


def p(label, value):
    print(f"{label:<74} {value}")


def growth(r):
    """What the money grew by, in percent, when each day's return (in percent) compounds."""
    return ((1 + r / 100).prod() - 1) * 100


def drawdown(r):
    """Largest fall of the money's value below its start or an earlier high, in percent."""
    value = (1 + r / 100).cumprod()
    return (value / value.cummax().clip(lower=1) - 1).min() * 100


def chance(k, n, q):
    """Chance of k or fewer winning days in n when each day wins with chance q, days independent."""
    return sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k + 1))


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
close = px.MS
ret = (close / close.shift(1) - 1) * 100            # each day's return in percent
before = ret.shift(1)                               # the return of the day before: the model's one input
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")               # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------- the model ----
print("== the model: one straight line, fitted once ==")
fit = before.notna() & (ret.index <= FIT_END)
use = ret.index > FIT_END
slope, intercept = np.polyfit(before[fit], ret[fit], 1)      # the library call: least squares, one input
a, b = round(intercept, 3), round(slope, 4)                  # the digits the post shows
forecast = (intercept + slope * before)[use]
r = ret[use]
n = len(r)
assert ret.index[fit].max() < r.index.min()                  # no day is both fitted on and used on
p("fitted on: first day / last day / days", f"{ret.index[fit][0]:%-d %B %Y} / {ret.index[fit][-1]:%-d %B %Y} / {fit.sum()}")
p("used on: first day / last day / days", f"{r.index[0]:%-d %B %Y} / {r.index[-1]:%-d %B %Y} / {n}")
p("the line: a (percent) / b", f"{a:+.3f} / {b:+.4f}")
p("fitted days: average return (percent a day) / growth of the shares", f"{ret[fit].mean():+.3f} / {growth(ret[fit]):+.2f}%")
p("used days: forecasts above zero / lowest forecast / highest forecast", f"{(forecast > 0).sum()} of {n} / {forecast.min():+.2f} / {forecast.max():+.2f}")

# ------------------------------------------------------- three processes ----
hold = forecast > 0                                  # decided at the close of the day before
A = r.where(hold, 0.0)                               # all the money follows the forecast
B = LIMIT * A                                        # the weighted average with 60% in cash, which returns zero
winning, losing = A > 0, A < 0                       # the model's winning and losing days
count = winning.astype(int).rolling(WINDOW).sum().shift(1)   # winning days among the ten days before
off = count <= FEW                                   # NaN (fewer than ten days so far) compares as False
C = B.where(~off, 0.0)
wins = int(winning.sum())
flat = int((hold & (r == 0)).sum())                  # days in the shares with a return of exactly zero
assert wins + int(losing.sum()) + flat == int(hold.sum())

rows = r.index[-12:]                                 # the post's table: the last twelve days
ten = rows[:WINDOW]                                  # the ten days the rule counts at the close of 24 November
print("\n== table 1: closes in dollars, returns and forecasts in percent ==")
base = ret.index[-13]
p(f"{day(base)}: close / return (the day before the table's twelve)", f"{close[base]:.2f} / {ret[base]:+.2f}")
for d in rows:
    p(f"{day(d)}: close / return / forecast / winning days in the ten days before / C holds",
      f"{close[d]:.2f} / {r[d]:+.2f} / {forecast[d]:+.2f} / {int(count[d])} / {'cash' if off[d] else '40% shares'}")
    by_hand = a + b * round(before[d], 2)            # the forecast redone from the digits the post shows
    assert f"{by_hand:+.2f}" == f"{forecast[d]:+.2f}", d
d = pd.Timestamp("2026-11-20")
prev = ret.index[ret.index.get_loc(d) - 1]
p(f"{day(d)}: close the day before / close / return", f"{close[prev]:.2f} / {close[d]:.2f} / {r[d]:+.2f}%")
p(f"{day(d)}: forecast = a + b x return of {day(prev)}", f"{a:+.3f} + {b * round(ret[prev], 2):+.3f} = {a + b * round(ret[prev], 2):+.3f}")
p(f"{day(d)}: B = {LIMIT} x return / B to two decimals", f"{LIMIT} x {r[d]:+.2f} = {LIMIT * round(r[d], 2):+.3f} / {B[d]:+.2f}")
p(f"{day(d)}: winning days among the ten days before / model in C", f"{int(count[d])} / {'off' if off[d] else 'on'}")
p(f"{day(ten[0])} to {day(ten[-1])}: winning / losing days of the model", f"{int(winning[ten].sum())} / {int(losing[ten].sum())}")
assert int(winning[ten].sum()) == FEW and off[rows[-2]] and off[rows[-1]] and not off[rows[:-2]].any()
c = rows[-2]                                         # the first day of the table on which C held cash
p(f"{day(c)}: B = {LIMIT} x return / C", f"{LIMIT} x {r[c]:+.2f} = {LIMIT * round(r[c], 2):+.3f} / {C[c]:.2f}")

print(f"\n== the {n} days the model was used on ==")
print(f"  {'process':<44} {'growth':>9} {'worst day':>10} {'max drawdown':>13}")
names = {"A. The forecast alone": A, "B. Position limit of 40%": B, "C. As B, with the switch-off rule": C}
for name, x in names.items():
    print(f"  {name:<44} {growth(x):>+8.2f}% {x.min():>+9.2f}% {drawdown(x):>+12.2f}%")
p("growth of the shares held on every day (price change)", f"{(close[r.index[-1]] / close[ret.index[fit][-1]] - 1) * 100:+.2f}%")
p("days A was in the shares / in cash", f"{hold.sum()} / {(~hold).sum()}")
p("the model's winning days / losing days / days with a return of zero / hit rate", f"{wins} / {losing.sum()} / {flat} / {wins / hold.sum():.1%}")
p("worst day of A", f"{day(A.idxmin())}: {A.min():+.2f}%")
p("days C had the model switched off / on", f"{off.sum()} / {n - off.sum()}")
p("first day C could switch off (ten days of record) / first day it did", f"{day(r.index[WINDOW])} / {day(off[off].index[0])}")
p("worst day of B and of C / was the model off in C that day", f"{day(B.idxmin())}: {B.min():+.2f}% and {day(C.idxmin())}: {C.min():+.2f}% / {'yes' if off[A.idxmin()] else 'no'}")
assert (winning == (r > 0)).all()                    # the forecast was above zero on every day: a winning day is a day the shares rose
p("days the shares rose / the model's winning days", f"{int((r > 0).sum())} / {wins}")
# The rule as it was first written counted losing days; a day with a return of zero is in neither count.
off_first = losing.astype(int).rolling(WINDOW).sum().shift(1) >= WINDOW - FEW
p(f"the rule as first written, {WINDOW - FEW} or more losing days of {WINDOW}: days in cash / growth / days it differs from C",
  f"{off_first.sum()} / {growth(B.where(~off_first, 0.0)):+.2f}% / {(off_first != off).sum()}")

# ------------------------------------------------ skill or luck: counting ----
print("\n== a record of winning days: how often does each kind of model show it? ==")
k10 = FEW
records = [comb(WINDOW, j) for j in range(k10 + 1)]
p(f"records of ten days: all / with {k10} or fewer winning days", f"{2 ** WINDOW:,} / {' + '.join(map(str, records))} = {sum(records)}")
p(f"no skill, 50% a day: {k10} or fewer of {WINDOW}", f"{sum(records)} / {2 ** WINDOW:,} = {sum(records) / 2 ** WINDOW:.1%}")
assert sum(records) / 2 ** WINDOW == chance(k10, WINDOW, 0.5)
for q in (0.5, 0.525, 0.6):
    p(f"each day wins with chance {q:.1%}: {k10} or fewer of {WINDOW} / {wins} or fewer of {n}",
      f"{chance(k10, WINDOW, q):.1%} / {chance(wins, n, q):.1%}")
ratio = lambda k, m, q: round(100 * chance(k, m, 0.5), 1) / round(100 * chance(k, m, q), 1)   # from the percentages shown
p(f"{k10} or fewer of {WINDOW}: times as likely at 50% as at 60%", f"{ratio(k10, WINDOW, 0.6):.1f}")
p(f"{wins} or fewer of {n}: times as likely at 50% as at 52.5%", f"{ratio(wins, n, 0.525):.1f}")
p("the rule leaves a 50% model switched on after ten days", f"{100 - round(100 * chance(FEW, WINDOW, 0.5), 1):.1f}%")

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
start = ret.index[fit][-1]
value = lambda x: pd.concat([pd.Series([100.0], index=[start]), 100 * (1 + x / 100).cumprod()])
for j, c in enumerate(off[off].index):               # the days C held only cash
    left = r.index[r.index.get_loc(c) - 1]
    ax.axvspan(left, c, color=cs.GREY, alpha=0.18, lw=0, label="_" if j else "days on which process C held only cash")
vA, vB, vC = value(A), value(B), value(C)
last = r.index[-1]
ax.plot(vA.index, vA, color=cs.MAROON, lw=2, label=f"A: the forecast alone decides all the money (ends at {vA[last]:.2f})")
ax.plot(vB.index, vB, color=cs.BLUE, lw=2, label=f"B: a position limit of 40% (ends at {vB[last]:.2f})")
ax.plot(vC.index, vC, color=cs.PURPLE, lw=2, ls=(0, (4, 2)), label=f"C: as B, with the switch-off rule (ends at {vC[last]:.2f})")
assert f"{B[d]:+.2f}" == f"{C[d]:+.2f}"              # one label serves B and C on the day the post opens with
cs.note(ax, minus(f"{day(d)}: A {A[d]:+.2f}%, B and C {B[d]:+.2f}%"), (d, vA[d]), (-30, -14))
ax.set_ylim(77, 112)
ax.set_xlim(right=last + pd.Timedelta(days=3))        # no tick for December: the data ends on 27 November
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.set_xlabel("Date (2026)")
ax.set_ylabel(f"Value of 100 dollars put in at the close of {day(start)} (dollars)")
cs.title(ax, "The same forecasts through three processes, June to November 2026")
ax.legend()
cs.save(fig, OUT / "processes.svg")
p("\nvalue of 100 dollars at the end: A / B / C", f"{vA[last]:.2f} / {vB[last]:.2f} / {vC[last]:.2f}")
