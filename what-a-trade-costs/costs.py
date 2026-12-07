# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "What a trade really costs".

Part 1 uses made-up round numbers for three well-known names (NKE, F, COST), so every number can
be redone by hand: an order book, the spread, a market order filled level by level, a short sale, a
cost rate and turnover.
Part 2 charges a cost rate on each position change to two rules on the blog's five tickers: a 20/100-day
crossover that trades a few times a year and a rule that trades about every second day.
Blog data: SPY, NVDA, GS, XOM, GLD, 2020-2025.  Run:  uv run examples/what-a-trade-costs/costs.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("what-a-trade-costs")


def p(label, value):
    print(f"{label:<72} {value}")


def walk(book, qty):
    """Fill a market order from the best price outwards: the fills and the average price."""
    left, paid, fills = qty, 0.0, []
    for price, size in book:
        take = min(size, left)
        fills.append((take, price)); paid += take * price; left -= take
        if left == 0:
            return fills, paid / qty
    raise ValueError("the book is not deep enough for this order")


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: an order book for NKE ==")
asks = [(80.02, 200), (80.06, 300), (80.10, 500), (80.20, 1000), (80.40, 2000)]   # (price, shares), best first
bids = [(79.98, 200), (79.94, 300), (79.90, 500), (79.80, 1000), (79.60, 2000)]
best_bid, best_ask = bids[0][0], asks[0][0]
spread, mid = best_ask - best_bid, (best_ask + best_bid) / 2
for (bp, bq), (ap, aq) in zip(bids, asks):
    p("bid: price x shares | ask: price x shares", f"{bp:.2f} x {bq:,} | {ap:.2f} x {aq:,}")
p("best bid / best ask / spread / mid", f"{best_bid:.2f} / {best_ask:.2f} / {spread:.2f} / {mid:.2f}")
p("half the spread: dollars a share / percent of the mid", f"{spread / 2:.2f} / {spread / 2 / mid:.3%}")
p("buy 100 at the ask, sell 100 at the bid: dollars lost", f"{100 * spread:.2f}")

print("\n== made-up: the spread in dollars and in percent ==")
quotes = {"F": (11.99, 12.01), "NKE": (best_bid, best_ask), "COST": (899.85, 900.15)}
for t, (b, a) in quotes.items():
    p(f"{t}: bid / ask / spread / mid / relative spread", f"{b:.2f} / {a:.2f} / {a - b:.2f} / {(a + b) / 2:.2f} / {(a - b) / ((a + b) / 2):.4%}")

rel = {t: (a - b) / ((a + b) / 2) for t, (b, a) in quotes.items()}
p("F's relative spread, times COST's", f"{rel['F'] / rel['COST']:.1f}")

print("\n== made-up: a market buy on the NKE book, level by level ==")
sizes = [200, 500, 1000, 2000, 4000]
avg = {}
for q in sizes:
    fills, avg[q] = walk(asks, q)
    over = avg[q] - mid
    p(f"buy {q:5,}: last fill / average price", f"{fills[-1][0]:,} at {fills[-1][1]:.2f} / {avg[q]:.3f}")
    p(f"buy {q:5,}: above the mid, a share / percent / dollars", f"{over:.3f} / {over / mid:.3%} / {over * q:,.0f}")
p("4,000 shares against 200: cost a share, times as large", f"{(avg[4000] - mid) / (avg[200] - mid):.1f}")
_, sell500 = walk(bids, 500)
p("sell 500: average price / below the mid, a share / dollars", f"{sell500:.3f} / {mid - sell500:.3f} / {(mid - sell500) * 500:,.0f}")
sent_at, moved, slip_shares = best_ask, 0.15, 100                                  # a buy smaller than the 200 shares at the best ask
p("slippage: best ask when the order is sent / when it trades / shares", f"{sent_at:.2f} / {sent_at + moved:.2f} / {slip_shares}")
p("slippage: a share / dollars", f"{moved:.2f} / {moved * slip_shares:,.0f}")
adv = 250_000
p("1% of an average daily volume of 250,000 shares: shares / dollars at the mid", f"{0.01 * adv:,.0f} / {0.01 * adv * mid:,.0f}")

print("\n== made-up: a short sale of 1,000 F shares ==")
shares, sold_at, dividend, fee = 1000, 12.00, 0.15, 50.0
for back_at in [10.00, 15.00]:
    gross = (sold_at - back_at) * shares
    p(f"sold at {sold_at:.2f}, bought back at {back_at:.2f}: gross / dividend ({dividend:.2f} a share) / borrow fee / net", f"{gross:+,.0f} / {dividend * shares:,.0f} / {fee:,.0f} / {gross - dividend * shares - fee:+,.0f}")
p("a buyer of 1,000 shares at 12.00 can lose at most (price falls to zero)", f"{sold_at * shares:,.0f}")

print("\n== made-up: one cost rate for a backtest ==")
commission, rate = 1.0, 0.0005
dollars = 500 * mid
book_cost = (avg[500] - mid) * 500
p("500 NKE shares at the mid: dollars traded", f"{dollars:,.0f}")
p("one trade of 500 from the book: spread and impact + commission", f"{book_cost:,.0f} + {commission:.0f} = {book_cost + commission:,.0f}")
p("round trip of 500 from the book: dollars / percent of the 40,000 dollars of shares", f"{2 * (book_cost + commission):,.0f} / {2 * (book_cost + commission) / dollars:.3%}")
p("round trip of 500: commission / spread and impact", f"{2 * commission:.0f} / {2 * book_cost:,.0f}")
p(f"the rate, {rate:.2%} ({rate:.4f}) of the dollars traded: one trade of 500 / round trip", f"{rate * dollars:,.0f} / {2 * rate * dollars:,.0f}")
p(f"one trade of 4,000: the rate says / the book says (before commission)", f"{rate * 4000 * mid:,.0f} / {(avg[4000] - mid) * 4000:,.0f}")
p("a round trip that earns 0.08% before two costs of 0.05%: the two costs / after them", f"{2 * rate:.2%} / {0.0008 - 2 * rate:+.2%}")

print("\n== made-up: turnover times the rate ==")
portfolio = 1_000_000
for traded, c in [(200_000, 0.0005), (1_000_000, 0.0005), (200_000, 0.002)]:
    turnover = traded / portfolio
    p(f"trade {traded:,} a day of {portfolio:,} at {c:.2%}: turnover / cost a day / cost a year (x 252)", f"{turnover:.0%} / {turnover * c:.3%} / {turnover * c * 252:.2%}")
p("first row in dollars: a day / a year", f"{200_000 * 0.0005:,.0f} / {200_000 * 0.0005 * 252:,.0f}")
for n in [10, 100, 1000]:
    p(f"{n:5,} whole-portfolio trades at {rate:.2%}: fraction of the money left / of 10,000 dollars", f"{(1 - rate) ** n:.4f} / {10_000 * (1 - rate) ** n:,.0f}")

# ------------------------------------------------------- part 2: real data ----
px = md.prices()
r = md.daily_returns(px)
COSTS = [0.0, 0.0005, 0.001, 0.005]
print("\n== real data: two rules on each ticker, a cost rate on each position change ==")
p("first / last day of returns / trading days", f"{r.index[0]:%d %B %Y} / {r.index[-1]:%d %B %Y} / {len(r):,}")


def rules(t):
    """1 on the days each rule holds the ticker, 0 on cash days; yesterday's signal, today's position."""
    price = px[t]
    slow = price.rolling(20).mean() > price.rolling(100).mean()      # 20-day average above the 100-day
    busy = price > price.shift(1)                                    # yesterday was an up day
    return {name: sig.astype(float).shift(1).reindex(r.index).fillna(0) for name, sig in [("20/100 crossover", slow), ("yesterday-up rule", busy)]}


res = {}
for t in md.TICKERS:
    for name, pos in rules(t).items():
        changes = pos.diff().abs().fillna(0)                         # 1 on each day the position changes
        for c in COSTS:
            res[(t, name, c)] = (1 + pos * r[t] - changes * c).cumprod()
        res[(t, name, "n")] = int(changes.sum())
    p(f"{t}: buy and hold", f"{(1 + r[t]).prod() - 1:+.1%}")
    for name in ["20/100 crossover", "yesterday-up rule"]:
        n = res[(t, name, "n")]
        p(f"{t} {name}: position changes / a year (x 252 / {len(r):,})", f"{n} / {n / len(r) * 252:.1f}")
        p(f"{t} {name}: return at no cost / at a cost rate of 0.05% / 0.1% / 0.5%", " / ".join(f"{res[(t, name, c)].iloc[-1] - 1:+.1%}" for c in COSTS))

print("\n== real data: SPY by hand ==")
for name in ["20/100 crossover", "yesterday-up rule"]:
    n, none = res[("SPY", name, "n")], res[("SPY", name, 0.0)].iloc[-1]
    p(f"{name}: percentage points lost to a cost rate of 0.1% / 0.5%", f"{100 * (none - res[('SPY', name, 0.001)].iloc[-1]):.1f} / {100 * (none - res[('SPY', name, 0.005)].iloc[-1]):.1f}")
    for c in [0.001, 0.005]:
        p(f"{name}: {1 - c:.3f}^{n} / growth with no cost x that / as a return", f"{(1 - c) ** n:.4f} / {none:.4f} x {(1 - c) ** n:.4f} = {none * (1 - c) ** n:.4f} / {none * (1 - c) ** n - 1:+.1%}")
    cost_year, earned_year = n / len(r) * 0.001 * 252, none ** (252 / len(r)) - 1
    p(f"{name}: turnover a day ({n} / {len(r):,}) / cost a year at 0.1% (x 252)", f"{n / len(r):.2%} / {cost_year:.2%}")
    gap = 100 * (res[("SPY", name, 0.0)] - res[("SPY", name, 0.001)])
    p(f"{name}: gap between the no-cost line and the 0.1% line at each year's end, points", " / ".join(f"{y}: {v:.1f}" for y, v in gap.groupby(gap.index.year).last().items()))
    p(f"{name}: return a year with no cost, {none:.4f}^(252 / {len(r):,}) - 1 / cost a year over that", f"{earned_year:+.2%} / {cost_year / earned_year:.2f}")

# ----------------------------------------------------------------- charts ----
cs.apply()

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "A made-up order book for NKE: shares waiting at each price")
ax.barh([b[0] for b in bids], [-b[1] for b in bids], height=0.03, color=cs.BLUE, label="bids: buyers waiting")
ax.barh([a[0] for a in asks], [a[1] for a in asks], height=0.03, color=cs.MAROON, label="asks: sellers waiting")
ax.axhline(mid, color=cs.GREY, lw=1, ls="--", label=f"mid price, {mid:.2f}")
cs.note(ax, f"best ask {best_ask:.2f}, {asks[0][1]} shares", (asks[0][1], best_ask), (40, 4), dot=False)
cs.note(ax, f"best bid {best_bid:.2f}, {bids[0][1]} shares", (-bids[0][1], best_bid), (-40, -4), dot=False)
cs.note(ax, f"{asks[-1][1]:,} shares at {asks[-1][0]:.2f}", (asks[-1][1], asks[-1][0] - 0.015), (-8, -14), dot=False)
ax.set_xlabel("Shares waiting (bids drawn to the left, asks to the right)")
ax.set_ylabel("Price (dollars)")
ax.set_xticks([-2000, -1000, 0, 1000, 2000]); ax.set_xticklabels(["2,000", "1,000", "0", "1,000", "2,000"])
ax.legend()
cs.save(fig, OUT / "book.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Two rules on SPY at no cost and at a cost rate of 0.1%, 2020 to 2025")
hold = 100 * ((1 + r["SPY"]).cumprod() - 1)
ax.plot(hold.index, hold, color=cs.GREY, lw=1, label="buy and hold SPY")
for name, col in [("20/100 crossover", cs.MAROON), ("yesterday-up rule", cs.BLUE)]:
    for c, ls, lw in [(0.0, "-", 1.6), (0.001, ":", 1.2)]:
        s = 100 * (res[("SPY", name, c)] - 1)
        ax.plot(s.index, s, color=col, ls=ls, lw=lw, label=f"{name}, {'no cost' if c == 0 else 'cost rate 0.1%'}")
end = lambda name, c: 100 * (res[("SPY", name, c)].iloc[-1] - 1)  # noqa: E731
last = r.index[-1]
minus = lambda v: f"{v:+.1f}%".replace("-", "−")  # noqa: E731
cs.note(ax, f"buy and hold {minus(hold.iloc[-1])}", (last, hold.iloc[-1]), (-40, 6))
cs.note(ax, f"crossover {minus(end('20/100 crossover', 0.0))},\n{minus(end('20/100 crossover', 0.001))} at 0.1%", (last, end("20/100 crossover", 0.001)), (-8, -46))
cs.note(ax, f"yesterday-up {minus(end('yesterday-up rule', 0.0))}", (last, end("yesterday-up rule", 0.0)), (-8, 16))
cs.note(ax, f"yesterday-up at 0.1%: {minus(end('yesterday-up rule', 0.001))}", (last, end("yesterday-up rule", 0.001)), (-8, -14))
ax.axhline(0, color=cs.GREY, lw=0.8)
ax.set_ylim(-75, 150)
ax.set_xlabel("Date")
ax.set_ylabel(f"Return since {px.index[0]:%-d %B %Y} (%)")
ax.legend()
cs.save(fig, OUT / "rules.svg")
