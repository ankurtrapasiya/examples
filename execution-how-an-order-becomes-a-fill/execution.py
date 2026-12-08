# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Execution: how an order becomes a fill, and what it costs on the way".

Part 1 uses made-up round numbers for two well-known names, so every number can be redone by
hand: an order book for WMT (four orders for the same 1,000 shares, the queue at one price, the
value of waiting), and one trading day for DIS (three ways to buy 30,000 shares, each measured
against three benchmark prices, and an order that is not completely filled).
Part 2 uses the blog data (SPY, NVDA, GS, XOM, GLD, daily adjusted closes, 2020-2025). The file
has one close a day and no order book, no volume and no prices inside the day, so it can show
one thing only: how far the price moved between a decision to buy and the fills.
Run:  uv run examples/execution-how-an-order-becomes-a-fill/execution.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("execution-how-an-order-becomes-a-fill")


def p(label, value):
    print(f"{label:<72} {value}")


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: an order book for WMT, and four orders to buy 1,000 shares ==")
ASKS = [(60.01, 500), (60.02, 700), (60.03, 800)]   # (price, shares), best first
BIDS = [(59.99, 600), (59.98, 900), (59.97, 1200)]
WANT = 1000
p("best bid / best ask / spread / mid price",
  f"{BIDS[0][0]:.2f} / {ASKS[0][0]:.2f} / {ASKS[0][0] - BIDS[0][0]:.2f} / {(BIDS[0][0] + ASKS[0][0]) / 2:.2f}")


def buy(shares, limit=None):
    """Fill a buy from the asks, best price first, never above the limit. Returns (filled, average)."""
    left, paid = shares, 0.0
    for price, size in ASKS:
        if limit is not None and price > limit + 1e-9:
            break
        take = min(size, left)
        paid += take * price
        left -= take
    filled = shares - left
    return filled, (paid / filled if filled else float("nan"))


for name, limit in (("market order", None), ("limit 60.02", 60.02), ("limit 60.01", 60.01), ("limit 59.99", 59.99)):
    filled, avg = buy(WANT, limit)
    p(f"{name}: filled now / average price / left over", f"{filled:,} / {avg:.3f} / {WANT - filled:,}")
assert buy(WANT) == buy(WANT, 60.02) and buy(WANT, 60.01)[0] == 500 and buy(WANT, 59.99)[0] == 0
p("market order: dollars above the mid price, a share and in all",
  f"{buy(WANT)[1] - 60.00:.3f} / {(buy(WANT)[1] - 60.00) * WANT:.0f}")

print("\n== made-up: the queue at 59.99 (price first, then time) ==")
QUEUE = [("A", 300), ("B", 200), ("C", 100), ("the fund", 1000)]   # in order of arrival


def sell_into(queue, shares):
    """A market sell fills the waiting buy orders in order of arrival."""
    out = []
    for who, size in queue:
        take = min(size, shares)
        shares -= take
        out.append((who, size, take))
    return out


for sell in (900, 600):
    fills = sell_into(QUEUE, sell)
    p(f"market sell of {sell}: filled A / B / C / the fund", " / ".join(str(f) for _, _, f in fills))
    p(f"market sell of {sell}: the fund's shares still waiting", f"{QUEUE[-1][1] - fills[-1][2]:,}")
assert sell_into(QUEUE, 900)[-1][2] == 300 and sell_into(QUEUE, 600)[-1][2] == 0
p("shares ahead of the fund when it joins", f"{sum(s for _, s in QUEUE[:-1]):,}")

print("\n== made-up: wait at the best bid, or buy at the best ask now (cents a share) ==")
SAVED, MISS = 2, 6      # filled at 59.99 and not 60.01; not filled, and bought later at 60.07
for prob in (0.5, 0.75, 0.9):
    p(f"fill probability {prob:.0%}: average gain from waiting", f"{prob * SAVED - (1 - prob) * MISS:+.1f}")
p("break-even fill probability: 6 / (2 + 6)", f"{MISS / (SAVED + MISS):.0%}")
assert abs(0.75 * SAVED - 0.25 * MISS) < 1e-12

print("\n== made-up: one day of DIS, an order to buy 30,000 shares ==")
Q, ARRIVAL, CLOSE = 30_000, 120.00, 120.22
VOL = np.array([300_000, 150_000, 100_000, 150_000, 300_000])     # shares the market trades, by interval
MID = np.array([120.00, 120.08, 120.10, 120.12, 120.20])          # mid price in each interval
DEPTH = VOL // 100              # shares at each ask price: 1% of the interval's volume
K = len(VOL)
p("day's volume / order as a share of it", f"{VOL.sum():,} / {Q / VOL.sum():.0%}")
p("volume by interval, percent of the day", " ".join(f"{v:.0%}" for v in VOL / VOL.sum()))
p("shares at each ask price, by interval", " ".join(f"{d:,}" for d in DEPTH))
p("shares at each ask price, percent of the interval's volume", " ".join(f"{d / v:.0%}" for d, v in zip(DEPTH, VOL)))
HALF_SPREAD = 1.0               # cents: the best ask is 1 cent above the mid price, the best bid 1 cent below


def walk(shares, depth):
    """Average cents above the mid price of a market buy: asks at 1, 2, 3... cents above the mid."""
    full, rest = divmod(int(shares), int(depth))
    cents = sum(depth * (k + 1) for k in range(full)) + rest * (full + 1)
    return cents / shares if shares else 0.0


schedules = {
    "one order at the open": np.array([Q, 0, 0, 0, 0]),
    "equal slices (TWAP)": np.full(K, Q // K),
    "slices by volume (VWAP)": Q * VOL // VOL.sum(),
}
market_vwap = (MID * VOL).sum() / VOL.sum()
p("market VWAP (each interval's trades at its mid price)", f"{market_vwap:.2f}")
p("plain average of the five mid prices", f"{MID.mean():.2f}")
results = {}
for name, q in schedules.items():
    assert q.sum() == Q
    above = np.array([walk(s, d) for s, d in zip(q, DEPTH)])      # cents above the mid, by slice
    fills = MID + above / 100
    avg = (fills * q).sum() / Q
    results[name] = avg
    p(f"{name}: shares by interval", " ".join(f"{s:,}" for s in q))
    p(f"{name}: percent of the interval's volume", " ".join(f"{s / v:.0%}" for s, v in zip(q, VOL)))
    p(f"{name}: cents above the mid, by slice", " ".join(f"{a:.1f}" for a in above))
    p(f"{name}: cents above the mid, whole order", f"{(above * q).sum() / Q:.1f}")
    p(f"{name}: average fill price", f"{avg:.3f}")
    for bench, price in (("arrival price", ARRIVAL), ("market VWAP", market_vwap), ("close", CLOSE)):
        p(f"{name}: cost against the {bench} (cents a share)", f"{100 * (avg - price):+.1f}")
vw = results["slices by volume (VWAP)"]
one = results["one order at the open"]
assert abs(100 * (one - ARRIVAL) - 5.5) < 1e-6 and abs(100 * (vw - ARRIVAL) - 12.0) < 1e-6
assert abs(100 * (results["equal slices (TWAP)"] - ARRIVAL) - 12.3) < 1e-6
assert abs(100 * (vw - market_vwap) - 2.0) < 1e-6 and abs(100 * (vw - CLOSE) + 10.0) < 1e-6
p("VWAP schedule against arrival: dollars / percent of the arrival price",
  f"{(vw - ARRIVAL) * Q:,.0f} / {(vw - ARRIVAL) / ARRIVAL:.2%}")
p("one order against arrival: dollars", f"{(one - ARRIVAL) * Q:,.0f}")
p("one order at the open: half the spread / market impact (cents a share)",
  f"{HALF_SPREAD:.1f} / {100 * (one - ARRIVAL) - HALF_SPREAD:.1f}")
p("how far the market VWAP is above the arrival price (cents)", f"{100 * (market_vwap - ARRIVAL):.1f}")
# the same day with every move of the mid price turned around: it falls where it rose
MID_DOWN = 2 * ARRIVAL - MID
down_vwap = (((MID_DOWN + 0.02) * schedules["slices by volume (VWAP)"]).sum() / Q)
p("mirror day: mid prices", " ".join(f"{m:.2f}" for m in MID_DOWN))
p("mirror day: VWAP schedule against arrival (cents a share)", f"{100 * (down_vwap - ARRIVAL):+.1f}")
p("mirror day: one order at the open against arrival (cents a share)", f"{100 * (one - ARRIVAL):+.1f}")
p("VWAP schedule: average of the two days (cents a share)",
  f"{100 * ((vw - ARRIVAL) + (down_vwap - ARRIVAL)) / 2:+.1f}")
assert abs(100 * (down_vwap - ARRIVAL) + 8.0) < 1e-6

print("\n== made-up: an order that is not completely filled ==")
FILLED, AVG_FILL = 24_000, 120.09
unfilled = Q - FILLED
part_filled = FILLED * (AVG_FILL - ARRIVAL)
part_missed = unfilled * (CLOSE - ARRIVAL)
p("filled shares x (average fill - arrival price)", f"{FILLED:,} x {AVG_FILL - ARRIVAL:.2f} = {part_filled:,.0f}")
p("unfilled shares x (close - arrival price)", f"{unfilled:,} x {CLOSE - ARRIVAL:.2f} = {part_missed:,.0f}")
p("implementation shortfall, dollars / cents a share of the 30,000", f"{part_filled + part_missed:,.0f} / {100 * (part_filled + part_missed) / Q:.1f}")
assert round(part_filled + part_missed) == 3480

print("\n== made-up: a stock with a daily volatility of 2%, daily returns independent ==")
S1 = 2.0


def slices_factor(n):
    """Volatility of the cost of n equal slices at the next n closes, in units of one day's volatility:
    day 1's return moves all n fills, day 2's moves n - 1 of them, and so on."""
    return np.sqrt(sum((j / n) ** 2 for j in range(1, n + 1)))


for d in (1, 4, 9):
    p(f"one order {d} day(s) after the decision: 2% x sqrt({d})", f"{S1 * np.sqrt(d):.2f}%")
p("five slices: (25 + 16 + 9 + 4 + 1) / 25", f"{slices_factor(5) ** 2:.2f}")
p("five slices: sqrt(2.2)", f"{slices_factor(5):.3f}")
p("one order at the first close / five slices / one order at the fifth close",
  f"{S1:.2f}% / {S1 * slices_factor(5):.2f}% / {S1 * np.sqrt(5):.2f}%")
assert abs(slices_factor(5) ** 2 - 2.2) < 1e-12 and abs(slices_factor(1) - 1) < 1e-12

# ------------------------------------------------------ part 2: real data ----
try:
    px = md.prices()
except (OSError, KeyError) as e:
    sys.exit(f"cannot read the prices file data/prices.csv: {e}")
r = md.daily_returns(px)
N = 5                                            # slices, one at each of the next five closes
print(f"\n== real data: {len(px)} closes, {len(r)} daily returns, {px.index[0].date()} to {px.index[-1].date()} ==")


def slice_cost(prices, n):
    """Cost against the arrival price of n equal slices bought at the next n closes, for every
    decision day: average of the next n closes over the close of the decision day, minus one."""
    nxt = sum(prices.shift(-k) for k in range(1, n + 1)) / n
    return (nxt / prices - 1).dropna()


def wait_cost(prices, d):
    """Cost against the arrival price of one order filled at the close d days later."""
    return (prices.shift(-d) / prices - 1).dropna()


starts = slice_cost(px, N).index
p("decision days with five closes after them", f"{len(starts):,}")
print("-- volatility of the cost against the arrival price (%), measured / rule from the one-day volatility")
table = {}
for t in px.columns:
    s1 = 100 * r[t].std()
    one_m = 100 * wait_cost(px[t], 1).loc[starts].std()
    sl_m = 100 * slice_cost(px[t], N).std()
    five_m = 100 * wait_cost(px[t], N).loc[starts].std()
    table[t] = (s1, one_m, sl_m, five_m)
    p(f"{t}: one-day volatility of the returns ", f"{s1:.2f}")
    p(f"{t}: correlation of a day's return with the next day's", f"{r[t].autocorr(1):+.3f}")
    p(f"{t}: one order at the next close, measured", f"{one_m:.2f}")
    p(f"{t}: five slices, measured / rule {slices_factor(N):.3f} x one day", f"{sl_m:.2f} / {s1 * slices_factor(N):.2f}")
    p(f"{t}: one order at the fifth close, measured / rule {np.sqrt(N):.3f} x one day", f"{five_m:.2f} / {s1 * np.sqrt(N):.2f}")
    p(f"{t}: measured over rule, five slices / fifth close", f"{sl_m / (s1 * slices_factor(N)):.2f} / {five_m / (s1 * np.sqrt(N)):.2f}")

print("-- average cost against the arrival price (%), and how the five-slice cost was spread")
for t in px.columns:
    c = 100 * slice_cost(px[t], N)
    p(f"{t}: average daily return x 3 / average cost of five slices", f"{3 * 100 * r[t].mean():+.2f} / {c.mean():+.2f}")
    p(f"{t}: share of decision days with a cost above zero", f"{(c > 0).mean():.1%}")
    p(f"{t}: share of decision days more than 1% above / more than 1% below arrival", f"{(c > 1).mean():.1%} / {(c < -1).mean():.1%}")
    p(f"{t}: highest cost and its decision day", f"{c.max():+.2f} on {c.idxmax().date()}")
    p(f"{t}: lowest cost and its decision day", f"{c.min():+.2f} on {c.idxmin().date()}")
nv = 100 * slice_cost(px["NVDA"], N)
p("NVDA: share of decision days more than 5% above / more than 5% below arrival", f"{(nv > 5).mean():.1%} / {(nv < -5).mean():.1%}")
p("NVDA: five-slice volatility over a cost rate of 0.05%", f"{nv.std() / 0.05:.0f}")
p("SPY: five-slice volatility over a cost rate of 0.05%", f"{table['SPY'][2] / 0.05:.0f}")

print("-- the same five fills against three benchmark prices (%), average / volatility")
for t in ("SPY", "NVDA"):
    fills = sum(px[t].shift(-k) for k in range(1, N + 1)) / N       # average price of the five fills
    for bench, price in (("the arrival price (close of the decision day)", px[t]),
                         ("the average of the five closes", fills),
                         ("the last of the five closes", px[t].shift(-N))):
        c = (100 * (fills / price - 1)).loc[starts]
        p(f"{t}: against {bench}", f"{c.mean():+.2f} / {c.std():.2f}")
        if "last" in bench:
            p(f"{t}: share of decision days with a cost below zero against the last close", f"{(c < 0).mean():.1%}")

# one decision day by hand: the day with NVDA's highest five-slice cost
day = nv.idxmax()
i = px.index.get_loc(day)
closes = px["NVDA"].iloc[i:i + N + 1]
p("NVDA, the decision day with the highest cost: close", f"{day.date()} {closes.iloc[0]:.4f}")
p("NVDA, the next five closes", " ".join(f"{v:.4f}" for v in closes.iloc[1:]))
p("NVDA, average of the five closes / cost against arrival", f"{closes.iloc[1:].mean():.4f} / {100 * (closes.iloc[1:].mean() / closes.iloc[0] - 1):+.2f}%")
assert abs(100 * (closes.iloc[1:].mean() / closes.iloc[0] - 1) - nv.max()) < 1e-9

# --------------------------------------------------------------- charts ----
cs.apply()

# 1. the made-up DIS day: mid price, the fills of the VWAP schedule, three benchmark prices
fig, ax = plt.subplots(figsize=(8, 4.2))
k = np.arange(1, K + 1)
ax.plot(k, MID, marker="o", color=cs.GREY, label="mid price in the interval")
ax.plot(k, MID + 0.02, marker="o", linestyle="none", color=cs.MAROON, label="fill of the slice, 2 cents above the mid price")
for y, c in ((ARRIVAL, cs.BLUE), (market_vwap, cs.PURPLE), (CLOSE, cs.GREEN), (vw, cs.MAROON)):
    ax.axhline(y, color=c, linestyle="--", linewidth=1, label="_")
cs.note(ax, f"arrival price {ARRIVAL:.2f}", (4.6, ARRIVAL), (0, 8), dot=False)
cs.note(ax, f"market VWAP {market_vwap:.2f}", (1.2, market_vwap), (0, -14), dot=False)
cs.note(ax, f"average fill {vw:.2f}", (1.2, vw), (0, 8), dot=False)
cs.note(ax, f"close {CLOSE:.2f}", (1.2, CLOSE), (0, 8), dot=False)
ax.set_xticks(k)
ax.set_xlim(0.7, 5.3)
ax.set_ylim(119.96, 120.28)
ax.set_xlabel("Interval of the made-up trading day (1 = the open, 5 = the close)")
ax.set_ylabel("Price of a DIS share (dollars, made up)")
cs.title(ax, "The fills of the VWAP schedule and three benchmark prices on a made-up day")
ax.legend()
cs.save(fig, OUT / "benchmarks.svg")

# 2. real data: the cost of five slices against the arrival price, by decision day
fig, ax = plt.subplots(figsize=(8, 4.2))
sp = 100 * slice_cost(px["SPY"], N)
ax.plot(nv.index, nv, color=cs.MAROON, linewidth=0.9, label="NVDA")
ax.plot(sp.index, sp, color=cs.BLUE, linewidth=0.9, label="SPY")
ax.axhline(0, color=cs.GREY, linewidth=0.8, label="_")
cs.note(ax, f"NVDA, {nv.idxmax():%-d %b %Y}: +{nv.max():.1f}%", (nv.idxmax(), nv.max()), (14, -4))
cs.note(ax, f"NVDA, {nv.idxmin():%-d %b %Y}: \u2212{-nv.min():.1f}%", (nv.idxmin(), nv.min()), (14, 0))
ax.set_ylim(nv.min() * 1.15, nv.max() * 1.15)
ax.set_xlabel("Decision day")
ax.set_ylabel("Cost against the arrival price (%)")
cs.title(ax, "Cost of five slices against the arrival price, by decision day, 2020 to 2025")
ax.legend()
cs.save(fig, OUT / "cost.svg")
