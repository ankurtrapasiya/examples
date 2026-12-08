# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Execution: how an order becomes a fill, and what it costs on the way".

One company: Costco (COST). Prices: one year of daily bars (open, high, low, close as quoted, not
adjusted for dividends, and volume in shares) to 20 November 2026, the last trading day before
the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py (--ohlcv) and
kept in ohlcv.csv next to this file, so the numbers never move.
Daily bars hold no bid, no ask, no order book and no price inside the day except the high and
the low. So the script does arithmetic on the bars only: it does not simulate an exchange.
Run:  uv run examples/execution-how-an-order-becomes-a-fill/execution.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("execution-how-an-order-becomes-a-fill")


def p(label, value):
    print(f"{label:<74} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
bars = pd.read_csv(Path(__file__).with_name("ohlcv.csv"), index_col="date", parse_dates=True).round(2)
day = lambda d: f"{d.day} {d:%b}"
money = lambda v: f"{v:,.2f}"
signed = lambda v: f"{v:+,.2f}".replace("-", "−")

SHARES = 100                                   # the order: buy 100 shares
DECIDED, FILLED = pd.Timestamp("2026-11-03"), pd.Timestamp("2026-11-04")
ten = bars.loc[DECIDED:"2026-11-16"]           # the post's table
LAST = ten.index[-1]
gap = bars.open - bars.close.shift(1)          # each day's open minus the close of the day before

# ------------------------------------------------------------ the ten days ----
print("== Table 1: Costco's daily bars as quoted, dollars ==")
p("first / last day of the year of bars / number of days", f"{bars.index[0]:%d %B %Y} / {bars.index[-1]:%d %B %Y} / {len(bars)}")
for d in ten.index:
    b = ten.loc[d]
    g = "" if d == DECIDED else signed(gap[d])
    p(f"{day(d)}: open / high / low / close / gap", f"{money(b.open)} / {money(b.high)} / {money(b.low)} / {money(b.close)} / {g}")
assert len(ten) == 10

# ------------------------------------------------- market order at the open ----
print("\n== a decision at the close of 3 Nov, a market order filled at the open of 4 Nov ==")
arrival, fill = bars.close[DECIDED], bars.open[FILLED]
p("arrival price (close of 3 Nov) / fill price (open of 4 Nov)", f"{money(arrival)} / {money(fill)}")
p("gap in dollars a share / in percent of the close before", f"{signed(fill - arrival)} / {signed((fill / arrival - 1) * 100)}%")
p(f"gap on {SHARES} shares, dollars", money(SHARES * (fill - arrival)))
p("volume of 4 Nov, shares / the order as a percent of it", f"{bars.volume[FILLED]:,.0f} / {SHARES / bars.volume[FILLED] * 100:.3f}%")
for d in ten.index[2:4]:
    p(f"the same decision at the close before {day(d)}: gap in dollars", signed(gap[d]))
assert round(fill - arrival, 2) == 17.57 and round(SHARES * (fill - arrival), 2) == 1757.00

# ------------------------------------------------------- two limit orders ----
print("\n== two limit orders to buy, sent after the close of 3 Nov ==")
b = bars.loc[FILLED]
after = bars.loc[FILLED:]                      # every day after the decision, to the end of the file
for limit in [1030.00, arrival]:
    reached = [day(d) for d in after.index[after.low <= limit]]
    p(f"limit {money(limit)}: open / low of 4 Nov / days when the low is at or below it", f"{money(b.open)} / {money(b.low)} / {reached or 'none to ' + day(bars.index[-1])}")
p("limit 1,030.00, if filled at its limit price: dollars above the close of 3 Nov", signed(1030.00 - arrival))
assert b.open > 1030.00 >= b.low and after.low.min() > arrival

# A limit price equal to each day's close, given the next day only.
next_low, prev_close = bars.low[1:], bars.close.shift(1)[1:]
hit = (next_low <= prev_close).sum()
p("the year: next day's low at or below the close / number of pairs of days / the other days", f"{hit} / {len(next_low)} / {len(next_low) - hit}")
assert prev_close[FILLED] == arrival and next_low[FILLED] > arrival   # 4 Nov is one of the other days

# ------------------------------------------ one fill, three benchmark prices ----
print("\n== the fill of 4 Nov against three benchmark prices ==")
four = b[["open", "high", "low", "close"]]
p("open + high + low + close of 4 Nov / their average", f"{money(four.sum())} / {four.mean():,.3f}")
benchmarks = {"arrival price, the close of 3 Nov": arrival, "average of the four prices of 4 Nov": four.mean(), "close of 4 Nov": b.close}
for name, price in benchmarks.items():
    cost = +1 * (fill - price)                 # side +1: a buy
    p(f"{name}: price / cost a share / on {SHARES} shares", f"{price:,.3f} / {cost:+,.3f} / {SHARES * cost:+,.2f}")
assert abs(four.mean() - 1041.365) < 1e-9 and round(fill - b.close, 2) == -9.64

# ------------------------------------------------ shares that never fill ----
print("\n== implementation shortfall: the market order, and the limit order at the arrival price ==")
p("market order: shares filled x (fill price - arrival price)", f"{SHARES} x {fill - arrival:.2f} = {money(SHARES * (fill - arrival))}")
for d in [FILLED, LAST]:
    miss = bars.close[d] - arrival
    p(f"limit order at the close of {day(d)}: shares not filled x (close - arrival price)", f"{SHARES} x ({money(bars.close[d])} - {money(arrival)}) = {SHARES} x {miss:.2f} = {money(SHARES * miss)}")
assert round(bars.close[LAST] - arrival, 2) == 94.48 and round(bars.close[FILLED] - arrival, 2) == 27.21

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
x = range(len(ten))
ax.vlines(x, ten.low, ten.high, color=cs.MAROON, lw=2, label="Costco's prices that day, from the low to the high")
ax.hlines(ten.open, [i - 0.22 for i in x], x, color=cs.MAROON, lw=2, label="left tick: the open; right tick: the close")
ax.hlines(ten.close, x, [i + 0.22 for i in x], color=cs.MAROON, lw=2)
ax.axhline(1030.00, color=cs.GREY, lw=1.5, ls="--", label="limit price 1,030.00")
ax.axhline(arrival, color=cs.BLUE, lw=1.5, ls="--", label=f"limit price {money(arrival)}, the close of 3 Nov")
cs.note(ax, f"market order:\nfilled at the open\nof 4 Nov, {money(fill)}", (1 - 0.22, fill), (0, 58))
cs.note(ax, f"low of 4 Nov, {money(b.low)}", (1, b.low), (30, -4))
cs.note(ax, f"close of 16 Nov, {money(bars.close[LAST])}", (len(ten) - 1 + 0.22, bars.close[LAST]), (-14, -92))
ax.set_xticks(list(x), [day(d) for d in ten.index])
ax.set_xlim(-0.6, len(ten) - 0.4)
ax.set_ylim(1005, 1125)
ax.set_xlabel("Trading day (November 2026)")
ax.set_ylabel("Costco's share price (dollars)")
cs.title(ax, "Costco's daily prices, 3 to 16 November 2026, with two limit prices")
ax.legend()
cs.save(fig, OUT / "bars.svg")
