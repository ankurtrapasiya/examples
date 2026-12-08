# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Frictions and capacity: a strategy that works small can fail big".

Part 1 uses made-up round numbers: two rules on one stock, a fast one and a slow one, and a cost
rate that grows with the square root of the order's share of a day's volume. It gives the account
size at which the costs take the whole return (capacity), and what four traders with the same
rule do to it.
Part 2 runs two moving-average rules (5/20 and 50/200 days, hold the ticker or cash) on the blog's
five tickers and finds the cost rate that takes each rule's whole return. The price file has no
volume and no spread, so the step from that cost rate to an order size uses the same rule of
thumb with each ticker's own daily volatility, and the result is a share of a day's volume.
Blog data: SPY, NVDA, GS, XOM, GLD, 2020-2025.
Run:  uv run examples/frictions-and-capacity-small-can-fail-big/capacity.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("frictions-and-capacity-small-can-fail-big")


def p(label, value):
    print(f"{label:<72} {value}")


def cost_rate(share, base, vol):
    """Cost of one trade as a fraction of its dollars: a part that does not grow with the order
    (half the spread and the commission) plus one day's volatility times the square root of the
    order's share of the average daily volume."""
    return base + vol * np.sqrt(share)


# ------------------------------------------------- part 1: made-up numbers ----
GROSS = 0.05                 # both rules earn 5% a year before costs
FAST, SLOW = 20, 4           # position changes a year; each one trades the whole account
BASE = 0.0005                # half the spread plus the commission: 0.05% of the dollars traded
VOL = 0.02                   # the stock's volatility: 2% a day
ADV = 100_000_000            # average daily volume, in dollars

print("== made-up: two rules, one flat cost rate ==")
FLAT = 0.001
for name, n in (("fast", FAST), ("slow", SLOW)):
    p(f"{name} rule: {n} position changes a year, turnover a year", f"{n:.0%}")
    p(f"  cost a year at a cost rate of {FLAT:.2%}", f"{n * FLAT:.1%}")
    p(f"  return after costs", f"{GROSS - n * FLAT:.1%}")
    p(f"  break-even cost rate = {GROSS:.0%} / {n}", f"{GROSS / n:.2%}")
p("trading days between two position changes of the fast rule, 252 / 20", f"{252 / FAST:.1f}")
assert abs((GROSS - FAST * FLAT) - 0.03) < 1e-12 and abs((GROSS - SLOW * FLAT) - 0.046) < 1e-12

print("\n== made-up: one trade by order size, average daily volume $100,000,000 ==")
for order in (10_000, 250_000, 1_000_000, 4_000_000, 25_000_000):
    share = order / ADV
    impact, c = VOL * np.sqrt(share), cost_rate(share, BASE, VOL)
    p(f"order ${order:>10,}: share of a day's volume / market impact / cost rate",
      f"{share:.2%} / {impact:.2%} / {c:.2%}")
    p("  in dollars: spread and commission / market impact / all",
      f"${order * BASE:,.0f} / ${order * impact:,.0f} / ${order * c:,.0f}")
i1, i4 = VOL * np.sqrt(0.01), VOL * np.sqrt(0.04)
p("order 4 times as large: market impact in percent, times", f"{i4 / i1:.1f}")
p("order 4 times as large: market impact in dollars, times", f"{4_000_000 * i4 / (1_000_000 * i1):.1f}")
assert abs(i1 - 0.002) < 1e-12 and abs(i4 - 0.004) < 1e-12


def after_costs(account, n, crowd=1):
    """Return a year after costs when `crowd` traders of this size send the same order on the same day."""
    return GROSS - n * cost_rate(crowd * account / ADV, BASE, VOL)


print("\n== made-up: the fast rule by account size ==")
for account in (10_000, 250_000, 1_000_000, 4_000_000):
    c = cost_rate(account / ADV, BASE, VOL)
    net = after_costs(account, FAST)
    p(f"account ${account:>9,}: cost rate / cost a year / return after costs / dollars a year",
      f"{c:.2%} / {FAST * c:.1%} / {net:+.1%} / ${account * net:+,.0f}")


def zero_size(n):
    """Account size at which the costs take the whole return: cost rate = GROSS / n."""
    return ((GROSS / n - BASE) / VOL) ** 2 * ADV


def best_size(n):
    """Account size that earns the most dollars a year (the derivative of dollars by size is zero)."""
    return ((GROSS - n * BASE) / (1.5 * n * VOL)) ** 2 * ADV


for name, n in (("fast", FAST), ("slow", SLOW)):
    z, b = zero_size(n), best_size(n)
    p(f"{name} rule: account size where the return after costs is zero", f"${z:,.0f} = {z / ADV:.2%} of a day's volume")
    p(f"{name} rule: account size with the most dollars a year", f"${b:,.0f} -> {after_costs(b, n):.2%} = ${b * after_costs(b, n):,.0f} a year")
    assert abs(after_costs(z, n)) < 1e-12
    grid = np.linspace(0.5 * b, 1.5 * b, 2001)
    assert abs(grid[np.argmax(grid * after_costs(grid, n))] - b) < 0.001 * b     # the formula agrees with a search
p("account size where the fast rule still returns 2.0%", f"${((0.03 / FAST - BASE) / VOL) ** 2 * ADV:,.0f}")
p("slow rule's zero size, times the fast rule's", f"{zero_size(SLOW) / zero_size(FAST):.0f}")
p("market impact each rule can pay: slow / fast / slow over fast",
  f"{GROSS / SLOW - BASE:.2%} / {GROSS / FAST - BASE:.2%} / {(GROSS / SLOW - BASE) / (GROSS / FAST - BASE):.0f}")
for account in (1_000_000, 4_000_000, 36_000_000):
    p(f"slow rule at ${account:,}: cost rate / return after costs",
      f"{cost_rate(account / ADV, BASE, VOL):.2%} / {after_costs(account, SLOW):+.1%}")
assert round(zero_size(FAST)) == 1_000_000 and round(zero_size(SLOW)) == 36_000_000

print("\n== made-up: splitting an order, and four traders with one rule ==")
p("fast rule, $4,000,000 as four orders of $1,000,000 on four days: cost rate / return",
  f"{cost_rate(0.01, BASE, VOL):.2%} / {after_costs(1_000_000, FAST):+.1%}")
p("fast rule, $250,000 alone: return after costs", f"{after_costs(250_000, FAST):+.1%}")
p("fast rule, $250,000 as one of four traders: cost rate / return",
  f"{cost_rate(4 * 250_000 / ADV, BASE, VOL):.2%} / {after_costs(250_000, FAST, crowd=4):+.1%}")
assert abs(after_costs(250_000, FAST) - 0.02) < 1e-12 and abs(after_costs(250_000, FAST, crowd=4)) < 1e-12

print("\n== made-up: two costs charged by time ==")
SHORT, FEE, DAYS = 100_000, 0.02, 126          # dollars sold short, borrow fee a year, trading days held
p("borrow fee on $100,000 short for 126 of 252 trading days at 2% a year", f"${SHORT * FEE * DAYS / 252:,.0f} = {FEE * DAYS / 252:.1%}")
OWN, LOAN, INTEREST = 1_000_000, 1_000_000, 0.06
gain = (OWN + LOAN) * GROSS
p("own $1,000,000 + loan $1,000,000 at 5%: gain / interest at 6% / kept", f"${gain:,.0f} / ${LOAN * INTEREST:,.0f} / ${gain - LOAN * INTEREST:,.0f}")
p("  return on the trader's own money, with the loan / without", f"{(gain - LOAN * INTEREST) / OWN:.1%} / {GROSS:.1%}")
assert SHORT * FEE * DAYS / 252 == 1000 and gain - LOAN * INTEREST == 40_000

# ------------------------------------------------- part 2: the five tickers ----
try:
    px = md.prices()
except (OSError, KeyError) as e:
    sys.exit(f"cannot read the prices file data/prices.csv: {e}")
r = md.daily_returns(px)
days = len(r)
ASSUMED_BASE = 0.0005        # half the spread plus commission: an assumption, the file has no spread
vol = r.std()                # one-day volatility of each ticker over the whole period


def rule(t, fast, slow):
    """1 on days the rule holds the ticker (yesterday's fast average above the slow one), else 0."""
    s = px[t]
    pos = (s.rolling(fast).mean() > s.rolling(slow).mean()).astype(float).shift(1)
    pos = pos.reindex(r.index).fillna(0)
    return pos, pos.diff().abs().fillna(0)        # the position, and 1 on each day it changes


def a_year(pos, changes, t, cost):
    """Return for each year of 252 days after charging `cost` on every position change."""
    return (1 + pos * r[t] - changes * cost).prod() ** (md.TRADING_DAYS / days) - 1


def break_even(pos, changes, t):
    """The cost rate at which the rule's return is zero (halve the interval 60 times)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if a_year(pos, changes, t, mid) > 0 else (lo, mid)
    return lo


print(f"\n== real: {days} daily returns, {r.index[0].date()} to {r.index[-1].date()} ==")
for t in md.TICKERS:
    p(f"{t}: one-day volatility", f"{vol[t]:.2%}")
results = {}
for fast, slow in ((5, 20), (50, 200)):
    print(f"-- the {fast}/{slow} rule --")
    for t in md.TICKERS:
        pos, ch = rule(t, fast, slow)
        n = int(ch.sum())
        gross, be = a_year(pos, ch, t, 0), break_even(pos, ch, t)
        share = ((be - ASSUMED_BASE) / vol[t]) ** 2
        results[fast, t] = (pos, ch, n, gross, be, share)
        p(f"{t}: position changes / a year / return a year at no cost",
          f"{n} / {n * md.TRADING_DAYS / days:.1f} / {gross:+.1%}")
        p(f"{t}: break-even cost rate / return a year divided by changes a year",
          f"{be:.2%} / {gross / (n * md.TRADING_DAYS / days):.2%}")
        p(f"{t}: order's share of a day's volume at the break-even cost rate", f"{share:.1%}")
        assert abs(a_year(pos, ch, t, be)) < 1e-9
        if fast == 5:
            # the same sum from the three-decimal digits the post shows, which must agree to 0.1%
            be3, vol3 = round(100 * be, 3), round(100 * vol[t], 3)
            shown = ((be3 - 100 * ASSUMED_BASE) / vol3) ** 2
            p(f"{t}: (({be3:.3f} - 0.050) / {vol3:.3f}) squared", f"{(be3 - 0.05) / vol3:.4f} squared = {shown:.4f} = {shown:.1%}")
            assert f"{shown:.1%}" == f"{share:.1%}"
p("50/200 rule: position changes of the five tickers together", sum(results[50, t][2] for t in md.TICKERS))
ratios = {t: results[50, t][4] / results[5, t][4] for t in md.TICKERS}
p("50/200 break-even cost rate, times the 5/20's: lowest / XOM / highest",
  f"{min(ratios.values()):.1f} ({min(ratios, key=ratios.get)}) / {ratios['XOM']:.1f} / {max(ratios.values()):.1f} ({max(ratios, key=ratios.get)})")
p("50/200 rule: lowest share of a day's volume at the break-even cost rate, in days of volume",
  f"{min(results[50, t][5] for t in md.TICKERS):.0f}")

p("NVDA against SPY, 5/20 rule: break-even cost rate, times / one-day volatility, times",
  f"{results[5, 'NVDA'][4] / results[5, 'SPY'][4]:.1f} / {vol['NVDA'] / vol['SPY']:.1f}")

print("-- XOM's 5/20 rule at three order sizes --")
pos, ch, n, gross, be, share = results[5, "XOM"]
p("XOM 5/20: return a year at no cost / position changes a year = 4.2 / 18.4", f"{4.2 / 18.4:.2f}%")
p("XOM 5/20: position changes a year x break-even cost rate = 18.4 x 0.22", f"{18.4 * 0.22:.1f}%")
for s in (0.001, share, 0.10):
    c = cost_rate(s, ASSUMED_BASE, vol["XOM"])
    p(f"order of {s:.1%} of a day's volume: cost rate / return a year", f"{c:.2%} / {a_year(pos, ch, 'XOM', c):+.1%}")
p("if a day's volume were $1,000,000,000 (made up), those orders are",
  " / ".join(f"${s * 1e3:,.1f} million" for s in (0.001, share, 0.10)))
for t in md.TICKERS:
    p(f"buy and hold {t}, return a year", f"{(1 + r[t]).prod() ** (md.TRADING_DAYS / days) - 1:+.1%}")

# ------------------------------------------------- charts ----
cs.apply()

# figure 1: the made-up fast rule, dollars a year by account size
fig, ax = plt.subplots(figsize=(8, 3.8))
sizes = np.linspace(1_000, 1_200_000, 400)
ax.plot(sizes / 1e3, sizes * after_costs(sizes, FAST), color=cs.MAROON, label="fast rule, one trader")
ax.axhline(0, color=cs.GREY, lw=0.8, ls="--", label="_zero")
b, z = best_size(FAST), zero_size(FAST)
cs.note(ax, f"\\$250,000: return {after_costs(250_000, FAST):.1%},\n\\${250_000 * after_costs(250_000, FAST):,.0f} a year",
        (250, 250_000 * after_costs(250_000, FAST)), (-14, 16))
cs.note(ax, f"most dollars: \\${b * after_costs(b, FAST):,.0f} a year\nat \\${b:,.0f}", (b / 1e3, b * after_costs(b, FAST)), (16, 16))
cs.note(ax, f"\\${z:,.0f}:\nreturn {abs(after_costs(z, FAST)):.1%}", (z / 1e3, 0), (14, 30))
ax.set_ylim(top=1.5 * b * after_costs(b, FAST))
ax.set_xlabel("Size of the account (thousands of dollars)")
ax.set_ylabel("Dollars earned after costs (a year)")
cs.title(ax, "The made-up fast rule: dollars earned a year, by account size")
ax.legend()
try:
    cs.save(fig, OUT / "capacity.svg")
except OSError as e:
    sys.exit(f"cannot write the chart: {e}")

# figure 2: the 5/20 rule on the five tickers, by the order's share of a day's volume
fig, ax = plt.subplots(figsize=(8, 3.8))
shares = np.geomspace(0.0001, 1.0, 200)
low = 0.0
for t, col in zip(md.TICKERS, (cs.MAROON, cs.BLUE, cs.GREY, cs.PURPLE, cs.AMBER)):
    pos, ch = results[5, t][:2]
    ys = np.array([a_year(pos, ch, t, cost_rate(s, ASSUMED_BASE, vol[t])) for s in shares])
    low = min(low, ys.min())
    ax.plot(100 * shares, 100 * ys, color=col, label=t)
ax.axhline(0, color=cs.GREY, lw=0.8, ls="--", label="_zero")
ax.set_xscale("log")
for t, off in (("XOM", (-8, -26)), ("GLD", (-10, -44)), ("SPY", (-10, 40))):
    s = results[5, t][5]
    cs.note(ax, f"{t}: zero at {s:.1%}", (100 * s, 0), off)
ax.set_ylim(bottom=100 * low - 8)
ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
ax.set_xlabel("Size of each order (% of a day's volume, log scale)")
ax.set_ylabel("Return of the 5/20 rule after costs (% a year)")
cs.title(ax, "The 5/20 rule on five tickers, by order size under the square-root rule")
ax.legend()
try:
    cs.save(fig, OUT / "order-size.svg")
except OSError as e:
    sys.exit(f"cannot write the chart: {e}")
