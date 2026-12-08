# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Data that lies: the bugs that look like alpha".

One company: Netflix (NFLX), which split each share into ten on 17 November 2025.
Prices: one year of closes to 28 September 2026, the last trading day before the post's date,
adjusted for share splits and dividends, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, with Yahoo's record of the
split in splits.csv and of dividends in dividends.csv (no rows), so the numbers never move.
Run:  uv run examples/data-that-lies/bias.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("data-that-lies")
HERE = Path(__file__).parent


def p(label, value):
    print(f"{label:<70} {value}")


day = lambda d: f"{d.day} {d:%b}"
full = lambda d: f"{d.day} {d:%B %Y}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

file = pd.read_csv(HERE / "prices.csv", index_col="date", parse_dates=True)["NFLX"]
split = pd.read_csv(HERE / "splits.csv", parse_dates=["date"]).iloc[0]
SPLIT, N = split.date, int(split.ratio)
before = file.index < SPLIT
# Yahoo's record has no Netflix dividend before the post's date: the split is the only adjustment.
dividends = pd.read_csv(HERE / "dividends.csv")
assert dividends.empty

# The file holds adjusted closes, so it has no jump. The close that was quoted on a day before
# the split is the adjusted close times the ratio; it comes out as a price to the cent.
quoted = file.where(~before, file * N).round(2)
assert np.allclose(file[before] * N, quoted[before], atol=1e-6)
# The adjusted close, redone from the quoted one: every close before the split times 1/N.
adjusted = quoted.where(~before, quoted / N)
assert np.allclose(adjusted, file, atol=1e-9)

r_q = quoted.pct_change().dropna()       # daily returns the quoted closes show
r = adjusted.pct_change().dropna()       # daily returns the adjusted closes show
assert np.allclose(r_q.drop(SPLIT), r.drop(SPLIT))   # the two differ on the split day only

# -------------------------------------------------- the split, on ten days ----
print("== the split ==")
p("split: first day at the new price / ratio", f"{full(SPLIT)} / {N}")
p("closes in the file / first / last", f"{len(file)} / {full(file.index[0])} / {full(file.index[-1])}")
p("dividends on Yahoo's record", len(dividends))
cents = np.isclose(file[before] * N * 100, (file[before] * N * 100).round(), atol=1e-6).sum()
p("closes before the split / rebuilt closes that are whole cents", f"{before.sum()} / {cents}")
i = file.index.get_loc(SPLIT)
rows = file.index[i - 6:i + 5]           # the post's table: six closes before the split, five from it
ten = rows[1:]                           # the ten days that have a return
print("\nday: quoted close, its return % / adjusted close, its return %")
for d in rows:
    a = f"{adjusted[d]:.3f}" if d < SPLIT else f"{adjusted[d]:.2f}"
    ret = "" if d == rows[0] else f"{r_q[d] * 100:+.2f}"
    ret_a = "" if d == rows[0] else f"{r[d] * 100:+.2f}"
    p(f"{day(d)}", f"{quoted[d]:,.2f} {ret:>7} / {a:>8} {ret_a:>6}")
prev = file.index[i - 1]
p(f"{day(SPLIT)}: return of the quoted close", f"{quoted[SPLIT]:.2f} / {quoted[prev]:,.2f} - 1 = {r_q[SPLIT]:+.2%}")
held = N * quoted[SPLIT]
p(f"{day(SPLIT)}: {N} new shares are worth / return of the holder", f"{held:,.2f} / {held / quoted[prev] - 1:+.2%}")
p(f"{day(SPLIT)}: return of the adjusted close", f"{adjusted[SPLIT]:.2f} / {adjusted[prev]:.3f} - 1 = {r[SPLIT]:+.2%}")
p(f"{day(prev)}: quoted close x 1/{N} = adjusted close", f"{quoted[prev]:,.2f} / {N} = {adjusted[prev]:.3f}")
assert abs(held / quoted[prev] - 1 - r[SPLIT]) < 1e-12   # the adjusted return is the holder's return
p("largest one-day fall of the year in the adjusted closes", f"{r.min():+.2%} on {full(r.idxmin())}")

print("\n== the year, holding every day ==")
first, last = file.index[0], file.index[-1]
hold_q, hold_a = quoted[last] / quoted[first] - 1, adjusted[last] / adjusted[first] - 1
p(f"first close, {full(first)}: quoted / adjusted", f"{quoted[first]:,.2f} / {adjusted[first]:.3f}")
p(f"last close, {full(last)}", f"{quoted[last]:.2f}")
p("return over the year: quoted closes / adjusted closes", f"{hold_q:+.2%} / {hold_a:+.2%}")

# -------------------------------------------------------------- look-ahead ----
# The rule: hold the share on the day after an up day, and cash (return zero) on the other days.
def tests(ret):
    """Returns of the wrong test, the right test and holding every day, with each day's part."""
    hold = (ret > 0).astype(int)                     # 1 on an up day: known only at that day's close
    wrong = hold * ret                               # the position earns the return of its own day
    right = hold.shift(1, fill_value=0) * ret        # the position earns the next day's return
    return wrong, right, ret


def total(x):
    return (1 + x).prod() - 1


print("\n== look-ahead: the rule on the ten days ==")
w10, g10, h10 = tests(r[ten])
print("day: return % / up day / earned by the wrong test / earned by the right test")
for d in ten:
    cell = lambda x: f"{x[d] * 100:+.2f}" if x[d] != 0 else "cash"
    p(f"{day(d)}", f"{r[d] * 100:+.2f} / {'up' if r[d] > 0 else 'down'} / {cell(w10)} / {cell(g10)}")
p("ten days: wrong test / right test / holding every day", f"{total(w10):+.2%} / {total(g10):+.2%} / {total(h10):+.2%}")
for name, x in [("wrong", w10), ("right", g10)]:
    factors = [round(1 + v, 4) for v in x[x != 0]]
    shown = np.prod(factors)
    p(f"{name} test, the days it holds, compounded", " x ".join(f"{f:.4f}" for f in factors) + f" = {shown:.4f}")
    assert round(shown, 4) == round(1 + total(x), 4)   # the product redoes from the digits shown
assert abs(total(h10) - (adjusted[ten[-1]] / adjusted[rows[0]] - 1)) < 1e-12
p("holding the ten days: last close / first close - 1", f"{adjusted[ten[-1]]:.2f} / {adjusted[rows[0]]:.3f} - 1 = {total(h10):+.2%}")

print("\n== look-ahead: the rule on the year ==")
w, g, h = tests(r)
p("days with a return / up days / down days / days with no change", f"{len(r)} / {(r > 0).sum()} / {(r < 0).sum()} / {(r == 0).sum()}")
p("days held: wrong test / right test", f"{(w != 0).sum()} / {(g != 0).sum()}")
p("year: wrong test / right test / holding every day", f"{total(w):+.2%} / {total(g):+.2%} / {total(h):+.2%}")
p("wrong test: days with a loss / right test: days with a loss", f"{(w < 0).sum()} / {(g < 0).sum()}")
p("value of $1 at the end: wrong test / right test / holding", f"{1 + total(w):.2f} / {1 + total(g):.2f} / {1 + total(h):.2f}")
assert abs(total(h) - hold_a) < 1e-12

# ------------------------------------------------------------------ charts ----
cs.apply()
fmt = mdates.DateFormatter("%b %Y")

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(quoted.index, quoted, color=cs.MAROON, lw=2, label="quoted close: the price on the day")
ax.plot(adjusted.index, adjusted, color=cs.BLUE, lw=2, label="adjusted close: closes before the split divided by ten")
cs.note(ax, f"{day(prev)}: {quoted[prev]:,.2f}", (prev, quoted[prev]), (22, 14))
cs.note(ax, f"{day(SPLIT)}: {quoted[SPLIT]:.2f}", (SPLIT, quoted[SPLIT]), (24, 34))
ax.set_ylim(0, quoted.max() * 1.08)
ax.xaxis.set_major_formatter(fmt)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlim(right=file.index[-1] + pd.Timedelta(days=2))   # stops before October, so no tick is after the last price
ax.set_xlabel("Trading day")
ax.set_ylabel("Price of one share (dollars)")
cs.title(ax, "Netflix's quoted close and adjusted close, year to 28 September 2026")
ax.legend()
cs.save(fig, OUT / "split.svg")

fig, ax = plt.subplots(figsize=(8, 4.6))
value = lambda x: (1 + x).cumprod()
vw, vg, vh = value(w), value(g), value(h)
ax.plot(vw.index, vw, color=cs.MAROON, lw=2, label="wrong test: the position earns the return of its own day")
ax.plot(vg.index, vg, color=cs.BLUE, lw=2, label="right test: the position earns the next day's return")
ax.plot(vh.index, vh, color=cs.GREY, lw=1.6, label="holding the share every day")
for name, v, off in [("wrong test", vw, (-16, 14)), ("right test", vg, (-16, 18)), ("holding", vh, (-16, -14))]:
    cs.note(ax, f"{name}: {v.iloc[-1]:.2f}", (v.index[-1], v.iloc[-1]), off)
ax.set_ylim(0, vw.max() * 1.14)
ax.xaxis.set_major_formatter(fmt)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlim(right=file.index[-1] + pd.Timedelta(days=2))   # stops before October, so no tick is after the last price
ax.set_xlabel("Trading day")
ax.set_ylabel("Value of 1 dollar at the start (dollars)")
cs.title(ax, "One rule on Netflix tested two ways, year to 28 September 2026")
ax.legend()
cs.save(fig, OUT / "look-ahead.svg")
