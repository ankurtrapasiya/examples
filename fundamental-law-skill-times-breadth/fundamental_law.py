# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "The fundamental law: skill times the root of independent bets".

One company: Morgan Stanley (MS). Prices: one year of adjusted closes to 30 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
A rule written before looking at any result makes one forecast a day; each forecast is one bet.
Run:  uv run examples/fundamental-law-skill-times-breadth/fundamental_law.py
"""
import sys
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("fundamental-law-skill-times-breadth")


def p(label, value):
    print(f"{label:<70} {value}")


day = lambda d: f"{d.day} {d:%b}"
word = {1: "up", -1: "down"}

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2).MS
ret = (px / px.shift(1) - 1) * 100
# Rule 1: up (+1) if the close of the day before is above the close before it, down (-1) if not.
rule1 = pd.Series(np.where(px.shift(1) > px.shift(2), 1, -1), index=px.index)
# Rule 2 looks one day further back: up if the close of the day before is above the close two days before it.
rule2 = pd.Series(np.where(px.shift(1) > px.shift(3), 1, -1), index=px.index)

year = pd.DataFrame({"close": px, "ret": ret, "forecast": rule1}).iloc[2:]   # the first bet needs two earlier closes
year["result"] = year.forecast * year.ret          # percent of the money bet: dollars on a $100 bet
ten = year.tail(10)                                # the post's table: the last ten bets
n = len(year)

# ------------------------------------------------------------ the ten days ----
print("== ten bets: close in dollars, return and result in percent ==")
for d in px.index[-12:-10]:
    p(f"{day(d)}: close / return (before the ten bets)", f"{px[d]:.2f} / {ret[d]:+.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / forecast / result", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {word[ten.forecast[d]]} / {ten.result[d]:+.2f}")
d, before = ten.index[5], ten.index[4]
p(f"{day(d)}: close the day before / that day / return", f"{px[before]:.2f} / {px[d]:.2f} / {(round(px[d] / px[before] - 1, 4)) * 100:+.2f}%")
p("ten bets: result above zero / below zero", f"{(ten.result > 0).sum()} / {(ten.result < 0).sum()}")
ic10 = ten.forecast.corr(ten.ret)
p("ten bets: information coefficient (correlation of forecast and return)", f"{ic10:+.2f}")

# ---------------------------------------------------------------- the year ----
print("\n== the year: one bet a day ==")
ic = year.forecast.corr(year.ret)
m, s = year.result.mean(), year.result.std()
p("first / last bet / number of bets", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {n}")
p("bets with a result above zero / below zero / of zero", f"{(year.result > 0).sum()} / {(year.result < 0).sum()} / {(year.result == 0).sum()}")
p("share of bets with a result above zero", f"{(year.result > 0).mean():.1%}")
p("information coefficient of the year", f"{ic:+.4f}")
p("average result / standard deviation of the results (percent)", f"{m:+.4f} / {s:.3f}")
p("ratio of one bet = average / standard deviation", f"{round(m, 4)} / {round(s, 3)} = {round(m, 4) / round(s, 3):+.4f}")
assert round(round(m, 4) / round(s, 3), 4) == round(m / s, 4)
p("average size of the return: bets above zero / bets below zero", f"{year.ret[year.result > 0].abs().mean():.2f}% / {year.ret[year.result < 0].abs().mean():.2f}%")

# ---------------------------------------------------- share right and skill ----
print("\n== forecasts of direction: information coefficient = 2 x share right - 1 ==")
for share in (0.50, 0.525):
    p(f"right {share:.1%} of the time", f"2 x {share} - 1 = {2 * share - 1:.2f}")

# --------------------------------------------------------------- many bets ----
print("\n== n independent bets, each with the year's standard deviation ==")
S = round(s, 3)
for k in (1, n):
    p(f"{k:>3} bets: sqrt(n) / standard deviation of their average", f"{sqrt(k):.2f} / {S} / {sqrt(k):.2f} = {S / round(sqrt(k), 2):.3f}%")
    assert round(S / round(sqrt(k), 2), 3) == round(s / sqrt(k), 3)

# ----------------------------------------------------------------- the law ----
print("\n== the law: information ratio = information coefficient x sqrt(breadth) ==")
for skill in (0.05, 0.10):
    for br in (100, 400):
        p(f"IC {skill:.2f}, {br} independent bets a year", f"{skill:.2f} x {sqrt(br):.2f} = {skill * sqrt(br):.2f}")
p("twice the bets: sqrt(2) / four times the bets: sqrt(4)", f"{sqrt(2):.3f} / {sqrt(4):.0f}")
root = round(sqrt(n), 2)
law, own = round(ic, 4) * root, round(m / s, 4) * root
p(f"the rule on Morgan Stanley: IC x sqrt({n})", f"{ic:+.4f} x {root} = {law:+.2f}")
p(f"the rule on Morgan Stanley: ratio of one bet x sqrt({n})", f"{m / s:+.4f} x {root} = {own:+.2f}")
assert round(law, 2) == round(ic * sqrt(n), 2) and round(own, 2) == round(m / s * sqrt(n), 2)
# The same number from the average of the n bets: its standard deviation is s / sqrt(n).
avg_sd = round(S / root, 3)
p(f"average result / standard deviation of the average of {n} bets", f"{round(m, 4)} / {avg_sd} = {round(m, 4) / avg_sd:+.2f}")
assert round(round(m, 4) / avg_sd, 2) == round(own, 2)
p("the same arithmetic with the sign of the IC turned", f"{-ic:+.4f} x {root} = {-law:+.2f}")

# ---------------------------------------------- two rules that share a day ----
print("\n== a second rule, on the days both rules have a forecast ==")
both = pd.DataFrame({"ret": ret, "one": rule1, "two": rule2}).iloc[3:]
both["pair"] = (both.one + both.two) * both.ret    # the two bets' results added
agree = both.one == both.two
gamma = both.one.corr(both.two)
p("days / same forecast / different forecast", f"{len(both)} / {agree.sum()} / {(~agree).sum()}")
p("correlation between the two rules' forecasts", f"{gamma:.2f}")
# Equation 6.9 supposes equal skill; the two measured coefficients are not equal.
p("information coefficient on these days: rule 1 / rule 2", f"{both.one.corr(both.ret):+.4f} / {both.two.corr(both.ret):+.4f}")
for d in ten.index[5:7]:
    p(f"{day(d)}: rule 1 / rule 2 / return / the two results added", f"{word[both.one[d]]} / {word[both.two[d]]} / {both.ret[d]:+.2f} / {both.pair[d]:+.2f}")
g = round(gamma, 2)
for c in (0.0, g, 1.0):
    p(f"correlation {c:.2f}: sqrt(2 / (1 + c)) / 2 / (1 + c)", f"{sqrt(2 / (1 + c)):.2f} / {2 / (1 + c):.2f}")
p("forecast with the same rule's forecast of the day before: rule 1 / 2", f"{round(both.one.autocorr(1), 2) + 0.0:.2f} / {round(both.two.autocorr(1), 2) + 0.0:.2f}")   # + 0.0 turns -0.00 into 0.00
r1 = both.one * both.ret
assert (both.pair[agree] == 2 * r1[agree]).all() and (both.pair[~agree].abs() < 1e-12).all()

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
br = np.arange(1, 501)
ax.plot(br, 0.10 * np.sqrt(br), color=cs.BLUE, lw=2, label="skill (information coefficient) 0.10")
ax.plot(br, 0.05 * np.sqrt(br), color=cs.MAROON, lw=2, label="skill (information coefficient) 0.05")
for bets in (100, 400):
    cs.note(ax, f"{bets} bets: {0.05 * sqrt(bets):.2f}", (bets, 0.05 * sqrt(bets)), (0, -22))
cs.note(ax, f"100 bets: {0.10 * sqrt(100):.2f}", (100, 0.10 * sqrt(100)), (0, 20))
ax.set_xlim(-10, 510)
ax.set_ylim(0, 2.4)                                # holds the top curve: 0.10 x sqrt(500) = 2.24
ax.set_xlabel("Breadth (independent bets a year)")
ax.set_ylabel("Information ratio the law gives")
cs.title(ax, "The information ratio the law gives, by breadth, for two levels of skill")
ax.legend()
cs.save(fig, OUT / "skill-breadth.svg")
