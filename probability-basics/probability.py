# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and chart for the post "Probability: how often something happens".

One company: Costco (COST). Two events are counted on its trading days: a down day (the close
is below the close before) and a big day (the close moved more than 2%, up or down).
Prices: one year of adjusted closes to 4 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/probability-basics/probability.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("probability-basics")
BIG = 2   # a big day: the close moved more than this many percent, up or down


def p(label, value):
    print(f"{label:<62} {value}")


def counts(r):
    """How many days are down, big, both, either, up, unchanged; and all days."""
    down, big = r < 0, r.abs() > BIG
    return pd.Series({"days": len(r), "down": down.sum(), "big": big.sum(), "both": (down & big).sum(),
                      "either": (down | big).sum(), "up": (r > 0).sum(), "unchanged": (r == 0).sum()})


def rules(label, c):
    """The five rules from the counts, with the checks the post shows."""
    n = c.days
    pd_, pb, both = c.down / n, c.big / n, c.both / n
    p(f"{label}: days / down / big / down and big / down or big", f"{n} / {c.down} / {c.big} / {c.both} / {c.either}")
    p(f"{label}: P(down) / P(big) / P(down and big)", f"{pd_:.3f} / {pb:.3f} / {both:.3f}")
    p(f"{label}: not: P(not down) = 1 - P(down)", f"{1 - round(pd_, 3):.3f} ({n - c.down} days: {c.up} up, {c.unchanged} unchanged)")
    p(f"{label}: or: P(down) + P(big), without the overlap", f"{round(pd_, 3) + round(pb, 3):.3f}")
    p(f"{label}: or: P(down) + P(big) - P(down and big)", f"{round(pd_, 3) + round(pb, 3) - round(both, 3):.3f} (counted {c.either / n:.3f})")
    p(f"{label}: or, cannot happen together: P(down) + P(up)", f"{round(pd_, 3) + round(c.up / n, 3):.3f} (P(up) {c.up / n:.3f}, counted {(c.down + c.up) / n:.3f})")
    p(f"{label}: given: P(down | big) = both / big", f"{c.both}/{c.big} = {c.both / c.big:.3f}")
    p(f"{label}: given: P(big | down) = both / down", f"{c.both}/{c.down} = {c.both / c.down:.3f}")
    p(f"{label}: and: P(big) x P(down | big)", f"{round(pb, 3)} x {c.both / c.big:.3f} = {round(pb, 3) * round(c.both / c.big, 3):.3f}")
    p(f"{label}: independent? P(down) x P(big) against the count", f"{round(pd_, 3) * round(pb, 3):.3f} against {both:.3f}")
    p(f"{label}: Bayes: P(down | big) x P(big) / P(down)", f"({c.both}/{c.big} x {c.big}/{n}) / ({c.down}/{n}) = {c.both}/{c.down} = {(c.both / c.big) * pb / pd_:.3f}")
    # the sums the post shows, redone from the digits shown
    assert c.down + c.big - c.both == c.either and c.down + c.up + c.unchanged == n
    assert round(round(pd_, 3) + round(pb, 3) - round(both, 3), 3) == round(c.either / n, 3)
    assert round(1 - round(pd_, 3), 3) == round((n - c.down) / n, 3)
    assert round(round(pb, 3) * round(c.both / c.big, 3), 3) == round(both, 3)
    assert abs((c.both / c.big) * pb / pd_ - c.both / c.down) < 1e-12


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["COST"]
year = (px / px.shift(1) - 1).dropna() * 100     # daily returns in percent
ten = year.tail(10)                               # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"

# ------------------------------------------------------------ the ten days ----
print("== ten days: close in dollars, return in percent ==")
start = px.index[-11]
p(f"{day(start)}: close (the day before the ten)", f"{px[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / direction / size",
      f"{px[d]:.2f} / {ten[d]:+.2f} / {'down' if ten[d] < 0 else 'up'} / {'big' if abs(ten[d]) > BIG else 'not big'}")
both_day = ten[(ten < 0) & (ten.abs() > BIG)].index
neither_day = ten[(ten >= 0) & (ten.abs() <= BIG)].index
assert len(both_day) == 1 and len(neither_day) == 1
d, before = both_day[0], ten.index[ten.index.get_loc(both_day[0]) - 1]
p(f"{day(d)}: close the day before / that day / return", f"{px[before]:.2f} / {px[d]:.2f} / {round(px[d] / px[before] - 1, 4) * 100:+.2f}%")
p("the one day that is neither down nor big", f"{day(neither_day[0])} ({ten[neither_day[0]]:+.2f}%)")
p("the big days of the ten", ", ".join(f"{day(d)} ({ten[d]:+.2f}%)" for d in ten[ten.abs() > BIG].index))
p("the days of the ten that are not down", ", ".join(f"{day(d)} ({ten[d]:+.2f}%)" for d in ten[ten >= 0].index))
rules("ten days", counts(ten))

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
c = counts(year)
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
p("the day with the same close as the day before", ", ".join(f"{d:%d %B %Y} ({px[d]:.2f})" for d in year[year == 0].index))
rules("year", c)
p("year: big days: down / not down", f"{c.both} / {c.big - c.both}")
p("year: days that are not big: down / not down", f"{c.down - c.both} / {c.days - c.big - (c.down - c.both)}")
p("year: Bayes with four decimals", f"{c.both / c.big:.4f} x {c.big / c.days:.4f} / {c.down / c.days:.4f} = "
  f"{round(c.both / c.big, 4) * round(c.big / c.days, 4) / round(c.down / c.days, 4):.4f} (counted {c.both / c.down:.4f})")

ratio = round(c.both / c.big, 3) / round(c.down / c.days, 3)
p("year: P(down | big) / P(down), the ratio Bayes' rule applies", f"{c.both / c.big:.3f} / {c.down / c.days:.3f} = {ratio:.2f}")
assert round(ratio, 2) == round((c.both / c.big) / (c.down / c.days), 2)

# Down days in every run of ten days in the year.
runs = (year < 0).rolling(10).sum().dropna().astype(int)
tally = runs.value_counts().sort_index()
p("runs of ten days in the year", len(runs))
p("down days in a run: fewest / most", f"{runs.min()} / {runs.max()}")
for k, v in tally.items():
    p(f"runs with {k} down days", v)
p("share of down days in a run: lowest / highest", f"{runs.min() / 10:.1f} / {runs.max() / 10:.1f}")
p("the year's share of down days, for ten days", f"{10 * c.down / c.days:.1f} down days")
assert runs.iloc[-1] == counts(ten).down and tally.sum() == len(runs)   # the last run is the post's table

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.bar(tally.index, tally.values, color=cs.GREY, width=0.7, label="runs of ten days in the year")
ax.bar([runs.iloc[-1]], [tally[runs.iloc[-1]]], color=cs.MAROON, width=0.7, label="runs with as many down days as Table 1")
mean_down = 10 * c.down / c.days
# "_" label: a vertical line has no y to show in a hover card, so the note names it instead
ax.axvline(mean_down, color=cs.BLUE, lw=1.5, ls="--", label="_the year's share")
cs.note(ax, f"the year's share, {c.down / c.days:.3f}:\n{mean_down:.1f} down days in ten", (mean_down, tally.max() + 8), (70, 0), dot=False)
cs.note(ax, f"{tally[runs.iloc[-1]]} runs had {runs.iloc[-1]} down\ndays; Table 1 is\none of them", (runs.iloc[-1], tally[runs.iloc[-1]]), (18, 52), dot=False)
for k, v in tally.items():
    ax.text(k, v + 1, str(v), ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(0, 11))
ax.set_xlim(-0.6, 10.6)
ax.set_ylim(0, tally.max() + 14)
ax.set_xlabel("Down days in a run of ten trading days")
ax.set_ylabel(f"Number of runs (of {len(runs)})")
cs.title(ax, "Costco: down days in every run of ten trading days in the year")
ax.legend()
cs.save(fig, OUT / "runs-of-ten.svg")
