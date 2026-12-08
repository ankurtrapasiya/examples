# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Indicators: a price pattern turned into a number".

One company: Nvidia (NVDA). Prices: one year of adjusted closes to 23 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
The script computes indicators and reads them. It runs no trading rule.
Run:  uv run examples/technical-indicators/indicators.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("technical-indicators")


def p(label, value):
    print(f"{label:<70} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NVDA"]
day = lambda d: f"{d.day} {d:%b}"
at = lambda s: pd.Timestamp(s)
before = lambda d, n: px.index[px.index.get_loc(d) - n]   # the trading day n rows before d

print("== the year ==")
p("first / last day / number of closes", f"{px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y} / {len(px)}")
low = px.idxmin()
p("lowest close of the year (day)", f"{px[low]:.2f} ({low:%d %B %Y})")

# ------------------------------------------------ Table 1: the 5-day average ----
# The average is rounded to the cent, as the table shows it; the gap is taken from that.
N = 5
exact = px.rolling(N).mean()             # only used to check the rounding and the rule below
avg = exact.round(2)
gap = (px - avg).round(2)
pct = gap / avg * 100
rows = px[at("2026-03-24"):at("2026-04-07")].index
print(f"\n== Table 1: close, {N}-day average, gap in dollars, gap in percent of the average ==")
for d in rows:
    shown = d >= low                      # the first four rows only feed the first average
    p(day(d), f"{px[d]:.2f}" + (f"  {avg[d]:.2f}  {gap[d]:+.2f}  {pct[d]:+.2f}" if shown else ""))
assert rows[4] == low and len(rows) == 10

d, prev = at("2026-03-31"), low           # the day the post works by hand
window = px[:d].tail(N)
p(f"{day(d)}: the five closes", " + ".join(f"{v:.2f}" for v in window))
p(f"{day(d)}: their sum / the average", f"{window.sum():.2f} / {window.sum() / N:.3f} -> {avg[d]:.2f}")
p(f"{day(d)}: gap = close - average", f"{px[d]:.2f} - {avg[d]:.2f} = {gap[d]:+.2f}")
p(f"{day(d)}: gap in percent of the average", f"{gap[d]:.2f} / {avg[d]:.2f} = {pct[d]:+.2f}%")
p(f"{day(d)}: the close rose from the day before by", f"{px[d] - px[prev]:.2f}")
out = before(d, N)
p(f"{day(d)}: (close in - close out) / {N}", f"({px[d]:.2f} - {px[out]:.2f} of {day(out)}) / {N} = {(px[d] - px[out]) / N:+.2f}")
p(f"{day(d)}: the average moved from / to", f"{avg[prev]:.2f} / {avg[d]:.2f} ({avg[d] - avg[prev]:+.2f})")
assert round(window.sum(), 2) == 853.69 and avg[d] == 170.74 and gap[d] == 2.98 and round(2.98 / 170.74 * 100, 2) == round(pct[d], 2) == 1.75
assert round((px[d] - px[out]) / N, 2) == round(avg[d] - avg[prev], 2) == -0.16
for d in [at("2026-04-01"), at("2026-04-02")]:
    out = before(d, N)
    p(f"{day(d)}: close / close {N} trading days before ({day(out)}) / average",
      f"{px[d]:.2f} / {px[out]:.2f} / {'rose' if exact.diff()[d] > 0 else 'fell'}")
cross = [day(d) for d in rows[5:] if np.sign(gap[d]) != np.sign(gap[before(d, 1)])]
p("Table 1: days on which the gap changes sign", ", ".join(cross))

# The rule the post states, checked on every day of the year and every window it uses:
# the n-day average moves by (close in - close out) / n, so it rises exactly when the close
# is above the close n trading days before.
for n in [5, 20, 50, 100]:
    move, rule = px.rolling(n).mean().diff().dropna(), ((px - px.shift(n)) / n).dropna()
    assert np.allclose(move, rule) and ((move > 1e-9) == (px > px.shift(n))[move.index]).all()
p("rule checked on every day for windows of", "5, 20, 50 and 100 days")

# ------------------------------------- Table 2: window length, lag and crossings ----
print("\n== Table 2: after the low, and crossings ==")
averages = {n: px.rolling(n).mean() for n in [5, 20, 50, 100]}
common = averages[50].dropna().index      # the days on which the 5-, 20- and 50-day averages all exist
p("days on which the three averages exist (first day)", f"{len(common)} ({common[0]:%d %B %Y})")
first = {}
for n, a in averages.items():
    assert a.diff()[low] < 0              # every average was falling on the day of the low
    first[n] = d = a.diff()[low:].iloc[1:].gt(0).idxmax()
    days = px.index.get_loc(d) - px.index.get_loc(low)
    p(f"{n}-day average: first rise after the low / trading days after",
      f"{day(d)} / {days} / close {px[d]:.2f}, {(px[d] / px[low] - 1):+.1%} above the low")
    p(f"   that day's close against the close {n} trading days before", f"{px[d]:.2f} > {px[before(d, n)]:.2f} ({before(d, n):%d %B %Y})")
    if n != 100:
        side = np.sign(px - a)[common]    # +1 when the close is above its average, -1 when below
        assert (side != 0).all()
        p(f"   crossings of the close and the {n}-day average on those {len(common)} days", int((side.diff().abs() > 0).sum()))
assert first[5] < first[20] < first[50] and first[100] == first[20]

# ------------------------------------------------------------ Table 3: scale ----
print("\n== Table 3: the largest gap below the 5-day average, in dollars and in percent ==")
for label, d in [("largest in percent", pct.idxmin()), ("largest in dollars", gap.idxmin())]:
    p(f"{label}: {d:%d %B %Y}: close / average / gap / gap in percent", f"{px[d]:.2f} / {avg[d]:.2f} / {gap[d]:+.2f} / {pct[d]:+.2f}%")
assert gap.idxmin() != pct.idxmin()
p("the average on the day of the largest dollar gap minus the other day's", f"{avg[gap.idxmin()] - avg[pct.idxmin()]:.2f}")
d = at("2026-03-31")
p(f"{day(d)}: gap in dollars / in percent if every close were doubled", f"{2 * px[d] - 2 * avg[d]:+.2f} / {(2 * px[d] - 2 * avg[d]) / (2 * avg[d]):+.2%}")

# Bollinger position on the day of the low, with the usual 20-day window.
avg20, sd20 = px.rolling(20).mean().round(2), px.rolling(20).std().round(2)
g20 = round(px[low] - avg20[low], 2)
p(f"{day(low)}: 20-day average / standard deviation of the 20 closes", f"{avg20[low]:.2f} / {sd20[low]:.2f}")
p(f"{day(low)}: gap / two standard deviations / Bollinger position", f"{g20:+.2f} / {2 * sd20[low]:.2f} / {g20 / (2 * sd20[low]):+.2f}")
p(f"{day(low)}: lower band = average - two standard deviations", f"{avg20[low] - 2 * sd20[low]:.2f}")
p(f"{day(low)}: gap to the 20-day average in percent", f"{g20 / avg20[low]:+.2%}")
assert px[low] < avg20[low] - 2 * sd20[low] and round((164.53 - 177.87) / (2 * 5.72), 2) == round(g20 / (2 * sd20[low]), 2) == -1.17

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
span = slice(at("2026-03-02"), at("2026-05-01"))
ax.plot(px[span].index, px[span], color=cs.GREY, lw=1.6, label="close")
p("chart: first / last day, highest close in it", f"{px[span].index[0]:%d %B} / {px[span].index[-1]:%d %B} / {px[span].max():.2f}")
for n, colour in [(5, cs.MAROON), (20, cs.BLUE), (50, cs.PURPLE)]:
    ax.plot(averages[n][span].index, averages[n][span], color=colour, lw=2, label=f"{n}-day average")
cs.note(ax, f"lowest close of the year,\n${px[low]:.2f} on {day(low)}", (low, px[low]), (-18, -6))
cs.note(ax, f"5-day average\nfirst rises, {day(first[5])}", (first[5], averages[5][first[5]]), (34, -34))
cs.note(ax, f"20-day average\nfirst rises, {day(first[20])}", (first[20], averages[20][first[20]]), (30, -40))
cs.note(ax, f"50-day average\nfirst rises, {day(first[50])}", (first[50], averages[50][first[50]]), (-30, 44))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
ax.set_ylim(156, 220)
ax.set_xlabel("Trading day (2026)")
ax.set_ylabel("Price (dollars)")
cs.title(ax, "Nvidia's close and three of its averages around the low of 30 March 2026")
ax.legend()
cs.save(fig, OUT / "after-the-low.svg")
