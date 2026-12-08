# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "What a trade really costs".

One company: Nvidia (NVDA). Prices: one year of closes, adjusted for dividends, to 1 October 2026,
the last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
The file has one close a day: no bids, no asks, no order sizes. So the cost of a trade is an
assumed cost rate, a fixed percentage of the dollars traded, charged on every trade.
Run:  uv run examples/what-a-trade-costs/costs.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("what-a-trade-costs")
COST = 0.0005      # the cost rate: 0.05% of the dollars traded, assumed for Nvidia
START = 10_000     # dollars put in


def p(label, value):
    print(f"{label:<74} {value}")


def cents(x):
    """Round dollars to the cent; fail on a half-cent tie, where the shown digits could differ."""
    assert abs((x * 100) % 1 - 0.5) > 1e-6, x
    return round(x, 2)


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NVDA"]
r = px.pct_change().dropna()
ten = r.tail(10)                      # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"     # noqa: E731

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
start = px.index[-11]
p(f"{day(start)}: close (the day before the ten)", f"{px[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close, return", f"{px[d]:.2f} {ten[d] * 100:+.2f}")
p("ten days: last close / first close - 1", f"{px.iloc[-1]:.2f} / {px[start]:.2f} - 1 = {px.iloc[-1] / px[start] - 1:+.2%}")

# ------------------------------------------------------- one trade's cost ----
print("\n== one trade at the cost rate ==")
p(f"cost rate / on ${START:,} of shares / a round trip (a buy and a sell)", f"{COST:.2%} / ${START * COST:.2f} / {2 * COST:.2%}")
# the cost rate on one share at the last close, and the spread whose half it is
share_cost = round(px.iloc[-1] * COST * 100, 1)
p("last close / cost rate in cents a share / the spread it is half of, in cents", f"{px.iloc[-1]:.2f} / {share_cost} / {2 * share_cost:.0f}")

# ------------------------------------------------- two rules, one cost rate ----
def two_rules(returns, label):
    """$10,000 held over the same days by two rules; each trade leaves 1 - COST of the money."""
    n = len(returns)
    before = START * (1 + returns).prod()
    hold = START * (1 - COST) * (1 + returns).prod() * (1 - COST)       # buy once, hold, sell once
    daily = START * ((1 - COST) * (1 + returns) * (1 - COST)).prod()    # buy, hold one day, sell: every day
    assert abs(hold - before * (1 - COST) ** 2) < 1e-6 and abs(daily - before * (1 - COST) ** (2 * n)) < 1e-6
    print(f"\n== {label}: ${START:,} in Nvidia, cost rate {COST:.2%} ==")
    p("days held / return before costs / ends with", f"{n} / {before / START - 1:+.2%} / {before:,.2f}")
    for rule, trades, end in [("buy and hold", 2, hold), ("daily rule", 2 * n, daily)]:
        left = (1 - COST) ** trades
        p(f"{rule}: trades / fraction left / ends with / return / cost", f"{trades} / {left:.4f} / {end:,.2f} / {end / START - 1:+.2%} / {round(before, 2) - round(end, 2):,.2f}")
        # the post's sum uses exact inputs: dollars put in x last close / first close x (1 - cost rate)^trades
        first_close = px[returns.index[0]] / (1 + returns.iloc[0])
        assert round(START * px[returns.index[-1]] / first_close * (1 - COST) ** trades, 2) == round(end, 2)
        assert f"{round(end, 2) / START - 1:+.2%}" == f"{end / START - 1:+.2%}"            # the Return column
    p("daily rule's cost / buy and hold's cost, from the dollars shown", f"{(round(before, 2) - round(daily, 2)) / (round(before, 2) - round(hold, 2)):.1f}")
    return before, hold, daily, n


two_rules(ten, f"ten days, {day(start)} to {day(ten.index[-1])} 2026")
p("one trade leaves / two trades leave, exactly", f"{1 - COST} / {(1 - COST) ** 2:.8f}")
before, hold, daily, n = two_rules(r, f"the year, {px.index[0]:%-d %B %Y} to {px.index[-1]:%-d %B %Y}")
p("first close / last close", f"{px.iloc[0]:.2f} / {px.iloc[-1]:.2f}")
p("hold ends above the daily rule by, dollars", f"{round(hold, 2) - round(daily, 2):,.2f}")

print("\n== turnover of the daily rule ==")
turnover = 2.0                        # a sell and a buy of the whole portfolio at each close
p("turnover a day / cost a day / added over the year's days", f"{turnover:.0%} / {turnover * COST:.2%} / {turnover * COST * n:.0%} ({n} days)")
left = (1 - COST) ** (2 * n)
p(f"compounded: {1 - COST}^{2 * n} / loss", f"{left:.4f} / {1 - left:.2%}")
double = before * (1 - 2 * COST) ** (2 * n)
p(f"daily rule at a cost rate of {2 * COST:.1%}: one trade leaves / ends with / return", f"{1 - 2 * COST} / {double:,.2f} / {double / START - 1:+.2%}")
assert round(START * px.iloc[-1] / px.iloc[0] * (1 - 2 * COST) ** (2 * n), 2) == round(double, 2)
assert round(1 - round(left, 4), 4) == round(1 - left, 4)

# -------------------------------------------------------------- short sale ----
print("\n== 100 shares sold short at a close, bought back at a later close ==")
SHARES, FEE = 100, 0.02               # borrow fee: 2% a year of the value of the shares sold, assumed
sold_on = ten.index[2]
sale = SHARES * px[sold_on]
fee_day = sale * FEE / n              # the year of the price file has n trading days of returns
p(f"sold short on {day(sold_on)} at / value of the shares sold", f"{px[sold_on]:.2f} / {sale:,.2f}")
p(f"borrow fee: {FEE:.0%} a year / {n} trading days = a day / dollars a day", f"{FEE / n:.3%} / {fee_day:.3f}")
for back_on in [ten.index[4], ten.index[-1]]:
    days = px.index.get_loc(back_on) - px.index.get_loc(sold_on)
    buy_back = SHARES * px[back_on]
    fall = cents(sale - buy_back)
    trades = cents(COST * (sale + buy_back))
    fee = cents(round(fee_day, 3) * days)
    assert fee == cents(fee_day * days)
    p(f"bought back on {day(back_on)} at {px[back_on]:.2f}, {days} trading days later: fall a share / value bought back", f"{px[sold_on] - px[back_on]:+.2f} / {buy_back:,.2f}")
    p(f"  fall in price x {SHARES} / trade costs / borrow fee / profit", f"{fall:+,.2f} / {trades:.2f} / {fee:.2f} / {fall - trades - fee:+,.2f}")
    p("  trade costs + borrow fee", f"{trades + fee:.2f}")
p(f"a buyer of {SHARES} shares at {px[sold_on]:.2f} can lose at most (price falls to zero)", f"{sale:,.2f}")

# ------------------------------------------------------------------- chart ----
cs.apply()
days_held = pd.Series(range(len(px)), index=px.index).clip(lower=1)   # a buy and a sell on the first day too
grow = START * px / px.iloc[0]
hold_line = grow * (1 - COST) ** 2                 # what is left if sold at that day's close
daily_line = grow * (1 - COST) ** (2 * days_held)
assert hold_line.iloc[0] == daily_line.iloc[0]     # the two lines start together
assert abs(hold_line.iloc[-1] - hold) < 1e-6 and abs(daily_line.iloc[-1] - daily) < 1e-6

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(hold_line.index, hold_line, color=cs.BLUE, lw=1.6, label="buy and hold: 2 trades in the year")
ax.plot(daily_line.index, daily_line, color=cs.MAROON, lw=1.6, label="daily rule: a sell and a buy at every close")
ax.axhline(START, color=cs.GREY, lw=1, ls="--", label=f"the ${START:,} put in")
end = px.index[-1]
cs.note(ax, f"buy and hold ends with ${hold:,.2f}", (end, hold), (-70, 26))
cs.note(ax, f"daily rule ends with ${daily:,.2f}", (end, daily), (-14, -76))
ax.set_ylim(min(daily_line.min(), hold_line.min()) - 1100, hold_line.max() + 900)   # room for the two labels
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Day the shares are sold")
ax.set_ylabel("Money left after costs (dollars)")
cs.title(ax, f"${START:,} in Nvidia for a year at a cost rate of {COST:.2%}: 2 trades against {2 * n}")
ax.legend()
cs.save(fig, OUT / "two-rules.svg")
