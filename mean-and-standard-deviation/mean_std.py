# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Mean and standard deviation: return and risk in two numbers".

One company: Apple (AAPL).
Prices: one year of closes, adjusted for dividends, to 18 September 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/mean-and-standard-deviation/mean_std.py
"""
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("mean-and-standard-deviation")


def p(label, value):
    print(f"{label:<74} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["AAPL"]
year = (px / px.shift(1) - 1).dropna() * 100     # daily returns in percent
ten = year.tail(10)                              # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")            # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
p(f"{day(px.index[-11])}: close (the day before the ten)", f"{px.iloc[-11]:.2f}")
r = ten.round(2)                                 # the returns as Table 1 shows them
mean10 = round(r.sum() / 10, 2)
dev = (r - mean10).round(2)                      # Table 2: each day's distance from the mean
sq = (dev ** 2).round(2)
for d in ten.index:
    p(f"{day(d)}: close / return / deviation / squared", f"{px[d]:.2f} / {r[d]:+.2f} / {dev[d]:+.2f} / {sq[d]:.2f}")
big = ten.idxmax()
p("sum of the ten returns / divided by 10 / the mean, two decimals", f"{r.sum():.2f} / {r.sum() / 10:.3f} / {mean10:+.2f}")
p("sum of the ten deviations (zero, but for the rounding of the mean)", f"{dev.sum():+.2f}")
p("sum of the ten squares", f"{sq.sum():.2f}")
var10, sd10 = sq.sum() / 9, (sq.sum() / 9) ** 0.5
p("variance = sum / 9", f"{var10:.2f}")
p("standard deviation = square root of 2.81", f"{2.81 ** 0.5:.2f}")
p(f"closest day to the mean / its return", f"{day(dev.abs().idxmin())} / {r[dev.abs().idxmin()]:+.2f}")
p(f"{day(big)}: its square / share of the sum of squares", f"{sq[big]:.2f} / {sq[big] / sq.sum():.0%}")
p(f"{day(big)}: deviation / standard deviation", f"{dev[big]:.2f} / {round(sd10, 2):.2f} = {dev[big] / round(sd10, 2):.1f}")
p("dividing by 10: variance / standard deviation", f"{sq.sum() / 10:.3f} / {(sq.sum() / 10) ** 0.5:.2f}")
# The sums the post shows, redone from the digits shown, agree with the unrounded returns.
assert abs((ten - ten.mean()).sum()) < 1e-9
assert round(sq.sum(), 2) == 25.26 and round(var10, 2) == round(ten.var(), 2) == 2.81
assert round(2.81 ** 0.5, 2) == round(sd10, 2) == round(ten.std(), 2) == 1.68
assert round((sq.sum() / 10) ** 0.5, 2) == round(2.526 ** 0.5, 2) == round(ten.std(ddof=0), 2) == 1.59
assert round(dev[big] / 1.68, 1) == round((ten[big] - ten.mean()) / ten.std(), 1)

# Another run of ten days with almost the same mean and a smaller spread.
calm = year[:"2025-11-11"].tail(10)
print("\n== a second run of ten days ==")
p("first / last day", f"{calm.index[0]:%d %B %Y} / {calm.index[-1]:%d %B %Y}")
p("mean / standard deviation", f"{calm.mean():+.2f} / {calm.std():.2f}")
p("lowest / highest return", f"{calm.min():+.2f} / {calm.max():+.2f}")
p("Table 1's ten days: lowest / highest return", f"{ten.min():+.2f} / {ten.max():+.2f}")

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
m, s = year.mean(), year.std()
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
p("mean / standard deviation (divide by 249)", f"{m:+.2f} / {s:.2f}  ({m:+.4f} / {s:.4f})")
p("standard deviation dividing by 250 / by 249, three decimals", f"{year.std(ddof=0):.3f} / {s:.3f}")

print("\n== volatility ==")
p("square root of 252", f"{252 ** 0.5:.2f}")
p("volatility for a year = 1.57 x 15.87", f"{round(s, 2) * round(252 ** 0.5, 2):.1f}%")
assert round(round(s, 2) * round(252 ** 0.5, 2), 1) == round(s * 252 ** 0.5, 1)
p("the mistake: 252 x 1.57", f"{252 * round(s, 2):.0f}%")

# ------------------------------------------------ the normal distribution ----
print("\n== the normal distribution against Apple's year ==")
normal = NormalDist()
z = (year - m) / s                               # each day's distance from the mean, in standard deviations
for k in (1, 2, 3):
    share = 2 * normal.cdf(k) - 1
    inside = (z.abs() <= k).sum()
    p(f"within {k}: normal share, beyond / Apple days, share", f"{share:.2%}, {1 - share:.2%} / {inside}, {inside / 250:.1%}")
p("beyond 3: 0.27% of 250 days / Apple days", f"{0.0027 * 250:.1f} / {(z.abs() > 3).sum()}")
assert round(0.0027 * 250, 1) == round(250 * (2 - 2 * normal.cdf(3)), 1)
for d in z[z.abs() > 3].index:
    p(f"  {d:%d %B %Y}: return / standard deviations from the mean", f"{year[d]:+.2f} / {z[d]:+.2f}")
low = year.idxmin()
gap = round(year[low], 2) - round(m, 2)
p(f"{low:%d %B %Y}: return / distance from the mean / in standard deviations", f"{year[low]:+.2f} / {gap:.2f} / {gap / round(s, 2):.1f}")
assert round(gap / round(s, 2), 1) == round(z[low], 1)
tail = 2 * normal.cdf(z[low])                    # a normal day at least that far from the mean, either side
p("normal distribution: one value in", f"{1 / tail:,.0f}")
# The post says "fewer than one in 500,000": true unrounded, from 7.49 / 1.57 and from the 4.8 shown.
shown = [gap / round(s, 2), round(gap / round(s, 2), 1)]
p("the same from the digits shown, 7.49 / 1.57 and 4.8: one value in", " / ".join(f"{1 / (2 * normal.cdf(x)):,.0f}" for x in shown))
assert min([1 / tail] + [1 / (2 * normal.cdf(x)) for x in shown]) > 500_000
zbig = (round(ten[big], 2) - round(m, 2)) / round(s, 2)
p(f"{day(big)}: (return - year's mean) / year's standard deviation", f"{round(ten[big], 2) - round(m, 2):.2f} / {round(s, 2):.2f} = {zbig:.2f}")
assert round(zbig, 2) == round(z[big], 2)
far = (z.abs() >= abs(z[big])).sum()
p(f"days of the year at least as far from the mean as {day(big)}", f"{far} of {len(year)}, one day in {len(year) / far:.0f}")

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 3.6))
rows = [(1, ten, cs.MAROON, f"ten days to {day(ten.index[-1])} 2026"), (0, calm, cs.BLUE, f"ten days to {day(calm.index[-1])} 2025")]
for y, x, colour, name in rows:
    ax.plot([x.mean() - x.std(), x.mean() + x.std()], [y, y], color=colour, lw=7, alpha=0.3, solid_capstyle="butt",
            label="one standard deviation on each side of the mean" if y else "_")
    ax.scatter(x, [y] * 10, color=colour, s=44, zorder=3, label=f"one day's return, {name}")
    ax.plot([x.mean()] * 2, [y - 0.2, y + 0.2], color=cs.INK, lw=2, label="the mean" if y else "_")
    ax.annotate(minus(f"{name}: mean {x.mean():+.2f}, standard deviation {x.std():.2f}"), (x.mean(), y + 0.2), xytext=(0, 4),
                textcoords="offset points", fontsize=9, ha="center", va="bottom").set_gid("chart-note")
cs.note(ax, minus(f"{day(big)}: {ten[big]:+.2f}"), (ten[big], 1), (0, -16))
cs.note(ax, minus(f"{day(ten.idxmin())}: {ten.min():+.2f}"), (ten.min(), 1), (0, -16))
ax.set_ylim(-0.5, 1.7)
ax.set_yticks([])
ax.grid(False)
ax.set_xlabel("Apple's daily return (%)")
cs.title(ax, "Two runs of ten days: almost the same mean, different spread")
ax.legend()
cs.save(fig, OUT / "two-runs.svg")

fig, ax = plt.subplots(figsize=(8, 5))
edges = np.arange(-7.5, 5.01, 0.5)               # bars half a percentage point wide
assert edges[0] <= year.min() and year.max() <= edges[-1]
ax.hist(year, bins=edges, color=cs.GREY, label="Apple: number of days")
xs = np.linspace(edges[0], edges[-1], 400)
ax.plot(xs, [len(year) * 0.5 * NormalDist(m, s).pdf(x) for x in xs], color=cs.MAROON, lw=2,
        label="normal distribution with the same mean and standard deviation")
for k in (-3, -2, -1, 1, 2, 3):
    ax.axvline(m + k * s, color=cs.BLUE, lw=1, ls="--", label="1, 2 and 3 standard deviations from the mean" if k == -3 else "_")
cs.note(ax, minus(f"{day(low)}: {year[low]:+.2f}"), (year[low], 1), (6, 26))
cs.note(ax, minus(f"{day(big)}: {ten[big]:+.2f}"), (ten[big], 2), (44, 50))
ax.set_xlim(-8, 7.4)
ax.set_xlabel("Apple's daily return (%)")
ax.set_ylabel(f"Number of days (of {len(year)})")
cs.title(ax, "Apple's 250 daily returns against a normal distribution")
ax.legend()
cs.save(fig, OUT / "against-normal.svg")
