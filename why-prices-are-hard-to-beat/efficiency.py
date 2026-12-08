# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and chart for the post "Why prices are hard to beat: efficiency, random walks and a roulette wheel".

One company: Google (Alphabet, GOOGL). Prices: one year of closes, adjusted for dividends, to
23 September 2026, the last trading day before the post's date, downloaded once from Yahoo
Finance by examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers
never move.
Run:  uv run examples/why-prices-are-hard-to-beat/efficiency.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("why-prices-are-hard-to-beat")


def p(label, value):
    print(f"{label:<70} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["GOOGL"]
year = (px / px.shift(1) - 1).dropna() * 100     # daily returns in percent
nxt = year.shift(-1)                             # the next day's return, beside each day
ten = year.tail(10)                              # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")            # chart labels use the same minus sign as the axis ticks
total = lambda r: (np.prod(1 + r / 100) - 1) * 100   # returns compound: multiply the growth factors

# ------------------------------------------------------------ the ten days ----
print("== ten days: close in dollars, return and next day's return in percent ==")
p(f"{day(px.index[-11])}: close (the day before the ten)", f"{px.iloc[-11]:.2f}")
for d in ten.index:
    after = f"{nxt[d]:+.2f}" if pd.notna(nxt[d]) else "(the prices end here)"
    p(f"{day(d)}: close / return / next day's return", f"{px[d]:.2f} / {ten[d]:+.2f} / {after}")
d = ten.index[2]
p(f"{day(d)}: close the day before / that day / return", f"{px[ten.index[1]]:.2f} / {px[d]:.2f} / {(px[d] / px[ten.index[1]] - 1) * 100:+.2f}%")
assert (ten.iloc[:3] > 0).all() and ten.iloc[3] < 0      # three up days in a row, then a down day
up10 = ten > 0
pairs10 = pd.DataFrame({"day": ten, "next": nxt[ten.index]}).dropna()   # nine pairs inside the table
p("ten days: up days / down days", f"{up10.sum()} / {(~up10).sum()}")
p("ten days: pairs of a day and the next day", len(pairs10))
p("ten days: after an up day, the next day was up", f"{(pairs10.next[pairs10.day > 0] > 0).sum()} of {(pairs10.day > 0).sum()}")
p("ten days: after a down day, the next day was up", f"{(pairs10.next[pairs10.day < 0] > 0).sum()} of {(pairs10.day < 0).sum()}")
p("ten days: correlation of a day's return with the next day's", f"{pairs10.day.corr(pairs10.next):+.2f}")

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
up, prev_up = year > 0, (year > 0).shift(1)      # prev_up is missing on the first day: no day before it
assert (year != 0).all()                         # no day closed unchanged, so every day is up or down
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
p("up days / down days / share of up days", f"{up.sum()} / {(~up).sum()} / {up.mean():.1%}")
after_up, after_down = up[prev_up == True], up[prev_up == False]   # noqa: E712
p("after an up day: days / up days / share", f"{len(after_up)} / {after_up.sum()} / {after_up.mean():.1%}")
p("after a down day: days / up days / share", f"{len(after_down)} / {after_down.sum()} / {after_down.mean():.1%}")
p("up days after an up day, if the share were that of all days", f"{len(after_up) * up.mean():.1f}")
assert len(after_up) + len(after_down) == len(year) - 1 and after_up.sum() + after_down.sum() == up.sum()
p("first close / last close / change over the year", f"{px.iloc[0]:.2f} / {px.iloc[-1]:.2f} / {(px.iloc[-1] / px.iloc[0] - 1) * 100:+.1f}%")
p("average up day / average down day (percent)", f"{year[up].mean():+.2f} / {year[~up].mean():+.2f}")
pairs = pd.DataFrame({"day": year, "next": nxt}).dropna()
rho = pairs.day.corr(pairs.next)
sd_luck = 1 / np.sqrt(len(year))                 # for independent returns: variance 1/T
p("pairs of a day and the next day", len(pairs))
p("correlation of a day's return with the next day's", f"{rho:+.3f}")
p("its standard deviation for independent days, 1/sqrt(250) / twice that", f"{sd_luck:.3f} / {2 * round(sd_luck, 3):.3f}")
p("the correlation in those standard deviations", f"{round(rho, 3) / round(sd_luck, 3):.1f}")
# A roulette wheel with 18 red, 18 black and 1 green pocket: a $1 bet on red.
print("\n== the wheel ==")
p("probability of red on a spin, 18/37", f"{18 / 37:.1%}")
p("expected value of a $1 bet on red, (18 - 19)/37 dollars", f"{(18 - 19) / 37:+.3f}")

# ------------------------------------------------------------ twenty rules ----
# A rule looks k trading days back: it holds Google today if that day was an up day (or, for the
# other ten rules, a down day) and holds cash, with a return of zero, on the other days.
# The rules look up to ten days back, so the test uses the last 240 days, in two halves of 120.
print("\n== rules that look at one earlier day, on two halves of 120 days ==")
test = year.index[10:]
first, second = test[:120], test[120:]
p("first half / second half", f"{first[0]:%d %b %Y} to {first[-1]:%d %b %Y} / {second[0]:%d %b %Y} to {second[-1]:%d %b %Y}")
hold = (total(year[first]), total(year[second]))
p("hold every day: first half / second half", f"{hold[0]:+.1f}% / {hold[1]:+.1f}%")
rows = []
for k in range(1, 11):
    for side in (True, False):
        held = up.shift(k) == side               # True on the days the rule holds Google
        rows.append((k, "up" if side else "down", total(year[first][held[first]]), total(year[second][held[second]]), int(held[first].sum())))
rules = pd.DataFrame(rows, columns=["back", "side", "first", "second", "held"])
for _, x in rules.iterrows():
    p(f"hold after {'an up' if x.side == 'up' else 'a down'} day {x.back} back: first / second / days held in first", f"{x['first']:+.1f}% / {x.second:+.1f}% / {x.held}")
one_up, one_down = rules.iloc[0], rules.iloc[1]
# The two rules that look one day back hold every day between them, so their growth factors multiply to holding every day.
assert abs((1 + one_up["first"] / 100) * (1 + one_down["first"] / 100) - (1 + hold[0] / 100)) < 1e-9
p("first half: growth factors of the two one-day rules, multiplied", f"{1 + one_up['first'] / 100:.3f} x {1 + one_down['first'] / 100:.3f} = {round(1 + one_up['first'] / 100, 3) * round(1 + one_down['first'] / 100, 3):.3f}")
best = rules.loc[rules["first"].idxmax()]
p("best rule of the first half", f"after a {best.side} day {best.back} back: {best['first']:+.1f}% on {best.held} days held, then {best.second:+.1f}%")
winners = rules[rules["first"] > hold[0]]
p("rules above holding every day in the first half", len(winners))
p("of those, above holding every day in the second half", int((winners.second > hold[1]).sum()))
p("rules above holding every day in the second half", int((rules.second > hold[1]).sum()))
p("rank of the first half's best rule in the second half (1 = best of 20)", int((rules.second > best.second).sum()) + 1)

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.scatter(pairs.day, pairs.next, color=cs.MAROON, s=16, alpha=0.75, zorder=3, label=f"one day and the next day, {len(pairs)} pairs")
xs = np.array([pairs.day.min(), pairs.day.max()])
slope = pairs.next.cov(pairs.day) / pairs.day.var()
ax.plot(xs, pairs.next.mean() + slope * (xs - pairs.day.mean()), color=cs.BLUE, lw=2, label="the straight line that fits the dots best")
cs.note(ax, minus(f"{day(d)} 2026:\n{year[d]:+.2f}%, then {nxt[d]:+.2f}%"), (year[d], nxt[d]), (26, -46))
ax.set_xlabel("Google's return on a day (%)")
ax.set_ylabel("Google's return on the next day (%)")
cs.title(ax, "Google's return on a day against its return on the next day")
ax.legend()
cs.save(fig, OUT / "next-day.svg")
