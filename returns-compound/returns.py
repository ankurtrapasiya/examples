# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and chart for the post "Returns compound: multiply, never add".

One company: Nvidia (NVDA). Prices: one year of adjusted closes to 16 September 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/returns-compound/returns.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("returns-compound")


def p(label, value):
    print(f"{label:<70} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NVDA"]
r = (px / px.shift(1) - 1).dropna()      # daily returns as fractions: 0.0320 is +3.20%
ten = r.tail(10)                         # the post's table: the last ten days
closes = px.tail(11)                     # the ten days and the day before them
day = lambda d: f"{d.day} {d:%b}"
pct = lambda x, n=2: f"{100 * x:+.{n}f}%"

# ---------------------------------------------------------- the daily return ----
print("== Table 1: closes in dollars, daily returns in percent ==")
p(f"{day(closes.index[0])}: close (the day before the ten)", f"{closes.iloc[0]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / growth factor", f"{px[d]:.2f} / {pct(ten[d])} / {1 + ten[d]:.4f}")
d0, d1 = closes.index[0], closes.index[1]
p(f"{day(d1)}: close before / close / rise in dollars", f"{px[d0]:.2f} / {px[d1]:.2f} / {px[d1] - px[d0]:.2f}")
p(f"{day(d1)}: rise / close before = return", f"{px[d1] - px[d0]:.2f} / {px[d0]:.2f} = {pct((px[d1] - px[d0]) / px[d0])}")
assert round((px[d1] - px[d0]) / px[d0], 4) == round(px[d1] / px[d0] - 1, 4)

# ------------------------------------------------- two days: a + b + a x b ----
print("\n== two days in a row: adding against multiplying (percent) ==")
for i in [1, 3]:                         # 2 and 3 Sep (both up); 4 and 8 Sep (up, then down)
    a, b = closes.index[i], closes.index[i + 1]
    ra, rb = round(ten[a], 4), round(ten[b], 4)            # the returns as the table shows them
    both = px[b] / closes.iloc[i - 1] - 1                  # from the prices
    p(f"{day(a)} and {day(b)}: a / b / a + b / a x b / multiplied",
      f"{pct(ra)} / {pct(rb)} / {pct(ra + rb)} / {pct(ra * rb)} / {pct(both)}")
    p(f"{day(a)} and {day(b)}: growth factors and their product", f"{1 + ra:.4f} x {1 + rb:.4f} = {(1 + ra) * (1 + rb):.4f}")
    assert round(100 * (ra + rb), 2) + round(100 * ra * rb, 2) == round(100 * both, 2)   # the row adds up as shown
    assert round((1 + ra) * (1 + rb), 4) == round(1 + both, 4)
p("up 10% then down 10%: 1.10 x 0.90 / return / a x b", f"{1.10 * 0.90:.2f} / {pct(1.10 * 0.90 - 1, 0)} / {pct(0.10 * -0.10, 0)}")

# ------------------------------------------------------ ten days and the year ----
print("\n== cumulative return: adding against multiplying ==")
shown = [round(100 * x, 2) for x in ten]                   # the ten returns as Table 1 shows them
total10 = closes.iloc[-1] / closes.iloc[0] - 1
p("ten days: the ten returns of Table 1 added", f"{sum(shown):+.2f}%")
p("ten days: growth factors multiplied, minus 1", pct((1 + ten).prod() - 1))
p("ten days: last close / first close - 1", f"{closes.iloc[-1]:.2f} / {closes.iloc[0]:.2f} - 1 = {pct(total10)}")
assert round(sum(shown), 2) == round(100 * ten.sum(), 2)
assert abs((1 + ten).prod() - 1 - total10) < 1e-12        # the ratios cancel
total = px.iloc[-1] / px.iloc[0] - 1
p("year: first close (date) / last close (date)", f"{px.iloc[0]:.2f} ({px.index[0]:%d %B %Y}) / {px.iloc[-1]:.2f} ({px.index[-1]:%d %B %Y})")
p("year: number of daily returns", len(r))
p("year: daily returns added / growth factors multiplied, minus 1", f"{pct(r.sum())} / {pct(total)}")
p("year: adding is above multiplying by (percentage points)", f"{round(100 * r.sum(), 2) - round(100 * total, 2):.2f}")
assert abs((1 + r).prod() - 1 - total) < 1e-12

# ---------------------------------------------------------------- recovery ----
print("\n== recovery: the gain that undoes a fall ==")
hi, lo = closes.idxmax(), closes[closes.idxmax():].idxmin()
fall = 1 - px[lo] / px[hi]
L = round(fall, 4)
p(f"high {day(hi)} / low {day(lo)} / fall", f"{px[hi]:.2f} / {px[lo]:.2f} / {pct(-fall)}")
p(f"a gain of {100 * L:.2f}% from the low: price / short of the high by", f"{px[lo] * (1 + L):.2f} / {px[hi] - round(px[lo] * (1 + L), 2):.2f}")
p("gain needed from the prices: high / low - 1", pct(px[hi] / px[lo] - 1))
p(f"gain needed from the formula: 1 / (1 - {L:.4f}) - 1 = 1 / {1 - L:.4f} - 1", pct(1 / (1 - L) - 1))
assert round(1 / (1 - L) - 1, 4) == round(px[hi] / px[lo] - 1, 4)
p("order does not matter: 1.0908 x 0.9168", f"{(1 + round(px[hi] / px[lo] - 1, 4)) * (1 - L):.4f}")
below = px / px.cummax() - 1                               # how far each close is below the highest close so far
trough = below.idxmin()
peak = px[:trough].idxmax()
Ly = round(-below.min(), 4)
p("year: largest fall from a high: high (date) / low (date) / fall", f"{px[peak]:.2f} ({peak:%d %B %Y}) / {px[trough]:.2f} ({trough:%d %B %Y}) / {pct(-Ly)}")
p(f"year: gain needed, 1 / (1 - {Ly:.4f}) - 1  /  from the prices", f"{pct(1 / (1 - Ly) - 1)} / {pct(px[peak] / px[trough] - 1)}")
p("gain needed minus the fall: ten days / the year (points)", f"{round(100 * (1 / (1 - L) - 1), 2) - 100 * L:.2f} / {round(100 * (1 / (1 - Ly) - 1), 2) - 100 * Ly:.2f}")
p("a fall of 50%: gain needed, 1 / 0.5 - 1 / gain minus the fall (points)", f"{pct(1 / 0.5 - 1, 0)} / {100 * (1 / 0.5 - 1) - 50:.0f}")

# ------------------------------------------- arithmetic and geometric mean ----
print("\n== the average daily return against the rate that compounds ==")
am10 = round(sum(shown) / 10, 3) / 100                     # the plain average of Table 1's returns
gm10 = (closes.iloc[-1] / closes.iloc[0]) ** (1 / 10) - 1
p("ten days: arithmetic mean = sum / 10", f"{sum(shown):+.2f} / 10 = {pct(am10, 3)}")
p("ten days: ten days at the arithmetic mean give", f"{1 + am10:.5f}^10 - 1 = {pct((1 + am10) ** 10 - 1)}")
p("ten days: geometric mean = (last / first)^(1/10) - 1", f"({closes.iloc[-1]:.2f} / {closes.iloc[0]:.2f})^(1/10) - 1 = {pct(gm10, 3)}")
p("ten days: ten days at the geometric mean give", f"{1 + round(gm10, 5):.5f}^10 - 1 = {pct((1 + round(gm10, 5)) ** 10 - 1)}")
assert round((1 + round(gm10, 5)) ** 10 - 1, 4) == round(total10, 4) and gm10 < am10
m, s2, g = r.mean(), r.var(), (px.iloc[-1] / px.iloc[0]) ** (1 / len(r)) - 1
# Five decimals: at four, the rounded m and s^2/2 give 0.0919 where the unrounded rule gives 0.0920.
m5, h5, g5 = round(100 * m, 5), round(100 * s2 / 2, 5), round(100 * g, 5)   # percent, as the post shows them
p("year: arithmetic mean m of the daily returns", pct(m, 5))
p("year: variance s^2 of the daily returns (as fractions) / half of it", f"{s2:.7f} / {s2 / 2:.7f} = {pct(s2 / 2, 5)}")
p("year: m - s^2/2", f"{m5:.5f} - {h5:.5f} = {m5 - h5:+.5f}%")
p("year: geometric mean g = (last / first)^(1/250) - 1", pct(g, 5))
p("year: g minus the rule (percentage points)", f"{g5:.5f} - {m5 - h5:.5f} = {g5 - (m5 - h5):.5f}")
assert round(m5 - h5, 5) == round(100 * (m - s2 / 2), 5)            # the shown digits give the unrounded rule
assert round(g5 - (m5 - h5), 5) == round(100 * (g - m + s2 / 2), 5)
mr, gr = round(m, 7), round(g, 7)                         # the two rates as the post shows them
# One decimal for the first: the rounded m gives 35.24 and the unrounded m 35.25.
p(f"year: 250 days at m, {1 + mr:.7f}^250 - 1", pct((1 + mr) ** len(r) - 1, 1))
p(f"year: 250 days at g, {1 + gr:.7f}^250 - 1", pct((1 + gr) ** len(r) - 1))
assert g < m and round((1 + gr) ** len(r) - 1, 4) == round(total, 4)
assert round((1 + mr) ** len(r) - 1, 3) == round((1 + m) ** len(r) - 1, 3)

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
mult, add = 100 * ((1 + r).cumprod() - 1), 100 * r.cumsum()
ax.plot(mult.index, mult, color=cs.MAROON, lw=2, label="growth factors multiplied, minus 1: what the shares returned")
ax.plot(add.index, add, color=cs.BLUE, lw=1.5, label="daily returns added")
assert (mult > add).any() and (add > mult).any()          # the post says the two lines cross
cs.note(ax, f"multiplied:\n{mult.iloc[-1]:+.2f}%", (mult.index[-1], mult.iloc[-1]), (-8, -95))
cs.note(ax, f"added:\n{add.iloc[-1]:+.2f}%", (add.index[-1], add.iloc[-1]), (-8, 58))
ax.set_xlim(right=px.index[-1] + pd.Timedelta(days=6))    # stops before October, so no tick is after the last price
ax.set_ylim(top=47)                                       # room above the lines for the upper label
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Trading day")
ax.set_ylabel(f"Return since {px.index[0].day} {px.index[0]:%B %Y} (%)")
cs.title(ax, "Nvidia's return through the year: added against multiplied")
ax.legend()
cs.save(fig, OUT / "added-against-multiplied.svg")
