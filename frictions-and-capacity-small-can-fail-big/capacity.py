# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Frictions and capacity: a strategy that works small can fail big".

One company: Tesla (TSLA). One year of daily closes (prices.csv, adjusted for dividends) and of
open, high, low, close and volume in shares as quoted (ohlcv.csv), to 12 November 2026, the last
trading day before the post's date. Both were downloaded once from Yahoo Finance by
examples/fetch_recent.py and are kept next to this file, so the numbers never move.

The cost of an order is a model, not a measurement of Tesla: an assumed 0.05% for a small order,
plus one day's volatility times the square root of the order divided by the average daily volume.
The year's 14 position changes and the 7% return before costs are assumed too: no trading rule is
run. The real inputs are Tesla's prices, volume and volatility.
Run:  uv run examples/frictions-and-capacity-small-can-fail-big/capacity.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("frictions-and-capacity-small-can-fail-big")
HERE = Path(__file__).parent


def p(label, value):
    print(f"{label:<74} {value}")


def money(x):
    """Dollars in words: $100,000, $149 million, $2 billion, $14.90 billion."""
    if x < 1e6:
        return f"${x:,.0f}"
    if x < 1e9:
        return f"${x / 1e6:.0f} million"
    return f"${x / 1e9:.2f} billion".replace(".00 ", " ")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(HERE / "prices.csv", index_col="date", parse_dates=True).round(2).TSLA
bars = pd.read_csv(HERE / "ohlcv.csv", index_col="date", parse_dates=True)
day = lambda d: f"{d.day} {d:%b}"

print("== the two files ==")
p("days / first / last", f"{len(px)} / {px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("largest gap between the adjusted close and the quoted close, dollars", f"{(px - bars.close.round(2)).abs().max():.2f}")
assert (px.index == bars.index).all() and (px == bars.close.round(2)).all()   # Tesla pays no dividend

# ---------------------------------------------------- table 1: the ten days ----
ORDER = 100_000_000          # the order of table 1, in dollars
ten = bars.tail(10).copy()
ten["close"] = px.tail(10)
ten["dollars"] = ten.close * ten.volume              # close times volume: about the dollars traded that day
ten["order_pct"] = 100 * ORDER / ten.dollars         # the order as a percent of it

print("\n== ten days: close ($), volume (million shares), close x volume ($ billion), a $100 million order (% of it) ==")
for d, row in ten.iterrows():
    p(day(d), f"{row.close:.2f} / {row.volume / 1e6:.3f} / {row.dollars / 1e9:.2f} / {row.order_pct:.2f}")
    # every cell redoes from the digits shown in the cells to its left
    assert f"{row.close * round(row.volume / 1e6, 3) / 1e3:.2f}" == f"{row.dollars / 1e9:.2f}", d
    assert f"{100 * ORDER / (round(row.dollars / 1e9, 2) * 1e9):.2f}" == f"{row.order_pct:.2f}", d
last = ten.index[-1]
m = round(ten.close[last] * round(ten.volume[last] / 1e6, 3))        # millions of dollars, from the digits shown
p(f"{day(last)}: close x volume in millions of dollars / the order as a percent of it", f"{m:,} / {100 * ORDER / (m * 1e6):.2f}")
p(f"{day(last)}: low / high of the day, dollars", f"{ten.low[last]:.2f} / {ten.high[last]:.2f}")
p("lowest / highest order percent in the ten days", f"{ten.order_pct.min():.2f} ({day(ten.order_pct.idxmin())}) / {ten.order_pct.max():.2f} ({day(ten.order_pct.idxmax())})")
p("days of the ten on which the order is above 1%", int((ten.order_pct > 1).sum()))

# Average daily volume in dollars over the ten days of table 1. The model uses it as the post
# shows it, to the nearest $10 million, so that every later sum redoes from the digits shown.
ADV = round(ten.dollars.mean(), -7)
p("average of the ten close x volume cells = average daily volume", money(ADV))
assert f"{ten.dollars.div(1e9).round(2).mean():.2f}" == f"{ADV / 1e9:.2f}"
p(f"the {money(ORDER)} order as a percent of the average daily volume", f"{ORDER / ADV:.2%}")
p("the order over the average daily volume in millions, 100 / 14,900", f"{100 / (ADV / 1e6):.2%} / {100 / (ADV / 1e6):.3%}")
p("1% of the average daily volume", money(0.01 * ADV))
ADV_YEAR = round((px * bars.volume).mean(), -7)      # the other choice of days: the whole year
p("the year's average of close x volume, for comparison", money(ADV_YEAR))

# ------------------------------------------------- the model of one order ----
r = px.pct_change().dropna()
SMALL = 0.0005               # assumed cost rate of a small order: 0.05% of its dollars
VOL = round(r.std(), 4)      # Tesla's one-day volatility over the year, as the post shows it
ACCOUNTS = [100_000, 100_000_000, 2_000_000_000]


def impact(order):
    """Market impact as a fraction of the order's dollars: one day's volatility times the
    square root of the order divided by the average daily volume."""
    return VOL * np.sqrt(order / ADV)


def cost_rate(order):
    return SMALL + impact(order)


print("\n== one order by size: assumed 0.05% + one day's volatility x sqrt(order / average daily volume) ==")
p("daily returns in the year / one-day volatility", f"{len(r)} / {VOL:.2%}")
for a, dec in zip(ACCOUNTS, (5, 3, 2)):              # decimals of the percent the post shows
    pct, c3 = round(100 * a / ADV, dec), round(100 * cost_rate(a), 3)
    p(f"order {money(a)}: % of average daily volume / market impact / cost rate / dollars at the cost rate shown",
      f"{pct:.{dec}f}% / {impact(a):.3%} / {c3:.3f}% / ${a * c3 / 100:,.0f}")
    # market impact redoes from the percent shown
    assert f"{100 * VOL * np.sqrt(pct / 100):.3f}" == f"{100 * impact(a):.3f}", a
a = ACCOUNTS[1]
share = round(a / ADV, 5)                            # 0.00671, the digits the post shows
root = round(np.sqrt(share), 4)
p(f"order {money(a)} from the digits shown: sqrt({share:.5f}) / 2.87 x that", f"{root:.4f} / {100 * VOL * root:.3f}%")
assert f"{100 * VOL * root:.3f}" == f"{100 * impact(a):.3f}"
p("order 100 times as large: market impact in percent, times", f"{impact(100 * a) / impact(a):.0f}")
p(f"cost rate of {money(ACCOUNTS[2])} over cost rate of {money(ACCOUNTS[0])}", f"{cost_rate(ACCOUNTS[2]) / cost_rate(ACCOUNTS[0]):.0f} times")
# the two larger orders of the table, from the three decimals the post shows
times, i_big, i_mid = ACCOUNTS[2] / ACCOUNTS[1], round(100 * impact(ACCOUNTS[2]), 3), round(100 * impact(ACCOUNTS[1]), 3)
p(f"order {money(ACCOUNTS[2])} over order {money(ACCOUNTS[1])}: times / market impact {i_big:.3f} / {i_mid:.3f} / square root of the times",
  f"{times:.0f} / {i_big / i_mid:.2f} / {np.sqrt(times):.2f}")
assert f"{i_big / i_mid:.2f}" == f"{np.sqrt(times):.2f}"

# -------------------------------------------------- a year, and the capacity ----
# The scenario: both numbers are assumed, neither is the result of a trading rule on Tesla.
N = 14                       # assumed position changes a year, each one order for the whole account
GROSS = 0.07                 # assumed return before costs: 7% a year, 0.5% for each of 14 position changes
print("\n== the scenario: assumed, not the result of any rule on Tesla ==")
p("position changes a year / turnover, each change one order for the whole account", f"{N} / {N:.0%}")


def after_costs(account, gross=GROSS, n=N):
    """Return a year after costs: return before costs minus turnover times the cost rate."""
    return gross - n * cost_rate(account)


def capacity(gross=GROSS, n=N):
    """Account size at which the return after costs is zero: cost rate = gross / n."""
    return ((gross / n - SMALL) / VOL) ** 2 * ADV


def shown_capacity(gross, n):
    """The capacity sum with each step rounded as the post shows it."""
    ratio = round((gross / n - SMALL) / VOL, 5)
    part = round(ratio ** 2, 5)
    return ratio, part, part * ADV


print(f"\n== a year at an assumed return before costs of {GROSS:.0%} and {N} position changes ==")
p("return before costs for each position change", f"{GROSS / N:.2%}")
for a in ACCOUNTS:
    c3 = round(100 * cost_rate(a), 3)
    p(f"account {money(a)}: cost rate / cost a year / return after costs / dollars a year",
      f"{c3:.3f}% / {N * cost_rate(a):.1%} / {after_costs(a):+.1%} / ${a * after_costs(a):+,.0f}")
    # cost a year and the return redo from the cost rate shown with three decimals
    assert f"{N * c3:.1f}" == f"{100 * N * cost_rate(a):.1f}" and f"{100 * GROSS - round(N * c3, 1):.1f}" == f"{100 * after_costs(a):.1f}", a

a, c3 = ACCOUNTS[1], round(100 * cost_rate(ACCOUNTS[1]), 3)
p(f"account {money(a)} with two decimals: {N} x {c3:.3f} / 7 minus that", f"{N * c3:.2f}% / {100 * GROSS - N * c3:.2f}%")
assert f"{N * c3:.2f}" == f"{100 * N * cost_rate(a):.2f}" and f"{100 * GROSS - N * c3:.2f}" == f"{100 * after_costs(a):.2f}"
cap = capacity()
ratio, part, cap_shown = shown_capacity(GROSS, N)
p("cost rate at which the return after costs is zero = 7% / 14", f"{GROSS / N:.2%}")
p("market impact that leaves = that minus 0.05%", f"{GROSS / N - SMALL:.2%}")
p("divided by the one-day volatility / squared = order over average daily volume", f"{ratio:.5f} / {part:.3%}")
p("capacity = that times the average daily volume", money(cap))
assert abs(after_costs(cap)) < 1e-12 and money(cap_shown) == money(cap)
p("capacity as a multiple of 1% of the average daily volume", f"{cap / (0.01 * ADV):.1f}")
# the answer depends on the days chosen for the average daily volume
p(f"capacity with the year's average, {part:.3%} of {money(ADV_YEAR)} / times the ten days' answer",
  f"{money(part * ADV_YEAR)} / {ADV_YEAR / ADV:.2f}")
p(f"the {money(ACCOUNTS[2])} account as a percent of the average daily volume", f"{ACCOUNTS[2] / ADV:.1%}")

print("\n== capacity when one assumption changes ==")
for label, g, n in (("return before costs 14% in place of 7%", 2 * GROSS, N), ("7 position changes in place of 14", GROSS, N // 2)):
    ratio2, part2, shown2 = shown_capacity(g, n)
    p(f"{label}: zero-return cost rate / market impact / ratio / order over volume / capacity",
      f"{g / n:.2%} / {g / n - SMALL:.2%} / {ratio2:.5f} / {part2:.2%} / {money(capacity(g, n))}")
    assert money(shown2) == money(capacity(g, n))
    grow = round(capacity(g, n) / cap, 2)
    p("  market impact left for one order, times / that squared = capacity, times / times the capacity shown",
      f"{(g / n - SMALL) / (GROSS / N - SMALL):.2f} / {grow:.2f} / {money(grow * round(cap, -6))}")
    assert abs(((g / n - SMALL) / (GROSS / N - SMALL)) ** 2 - capacity(g, n) / cap) < 1e-9
    assert money(grow * round(cap, -6)) == money(capacity(g, n))   # 4.46 x $366 million redoes the answer

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
sizes = np.geomspace(50_000, 2_500_000_000, 300)
ax.plot(sizes / 1e6, 100 * after_costs(sizes), color=cs.MAROON, lw=2, label="return after costs, by the model")
ax.axhline(100 * GROSS, color=cs.BLUE, lw=1.5, ls="--", label=f"return before costs, assumed: {GROSS:.0%}")
ax.axhline(0, color=cs.GREY, lw=0.8, label="_zero")
ax.scatter([a / 1e6 for a in ACCOUNTS], [100 * after_costs(a) for a in ACCOUNTS], color=cs.MAROON, s=44, zorder=3, label="_accounts")
minus = lambda s: s.replace("-", "−")
for a, off in zip(ACCOUNTS, ((6, -26), (-128, -22), (-150, 6))):
    cs.note(ax, minus(f"\\{money(a)}: {after_costs(a):+.1%}"), (a / 1e6, 100 * after_costs(a)), off)
cs.note(ax, f"capacity, \\{money(cap)}:\nreturn 0", (cap / 1e6, 0), (-150, -34))
ax.set_xscale("log")
ax.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
assert 100 * after_costs(sizes).min() > -11.5          # every point of the line is inside the axes
ax.set_ylim(-11.5, 11.5)
ax.set_xlabel("Size of the account (millions of dollars, log scale)")
ax.set_ylabel("Return for the year (%)")
cs.title(ax, f"Model's return by account size: {N} orders a year and {GROSS:.0%} before costs, both assumed")
ax.legend()
cs.save(fig, OUT / "capacity.svg")
