# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "What is quantitative finance?".

One company: Tesla (TSLA), with the market measured by SPY, a fund that tracks the S&P 500.
Prices: one year of adjusted closes to 28 August 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/what-is-quantitative-finance/quant.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("what-is-quantitative-finance")
N = 3            # the rule's average: this many closes, the day's own close included
START = 100      # dollars at the start of the year, for the chart
YEAR = 252       # trading days in a year


def p(label, value):
    print(f"{label:<74} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
close = px.TSLA
ret = (px / px.shift(1) - 1).dropna()        # daily returns as fractions
day = lambda d: f"{d.day} {d:%b}"
long_day = lambda d: f"{d.day} {d:%B %Y}"

# ---------------------------------------------------------------- the rule ----
# At each close: is the close above the average of the last N closes? Then hold Tesla on the
# next trading day; otherwise hold cash, which returns zero. A day with no answer yet is cash.
average = close.rolling(N).mean()
answer = close > average                      # False while the average does not exist yet
held = answer.shift(1, fill_value=False).reindex(ret.index)
rule = ret.TSLA.where(held, 0.0)

print("== ten days: Tesla's close in dollars, return in percent, the rule ==")
ten = close.index[-11:]                       # the day before the ten days, then the ten days
for d in ten:
    r = f"{100 * ret.TSLA[d]:+.2f}" if d != ten[0] else "     "
    a = f"{average[d]:.2f} -> {'hold Tesla' if answer[d] else 'hold cash'}" if d in ten[N - 1:] else "(fewer than three closes in the table)"
    p(f"{day(d)}: close / return / average of {N} closes -> the rule's answer for the next day", f"{close[d]:.2f} / {r} / {a}")
top = ten[5]                                  # the day of the post's opening question
nxt = ten[6]
p(f"{day(top)}: close the day before / close / return", f"{close[ten[4]]:.2f} / {close[top]:.2f} / {100 * round(close[top] / close[ten[4]] - 1, 4):+.2f}%")
three = close[ten[3:6]]
p(f"{day(top)}: the three closes / their average", f"{' + '.join(f'{c:.2f}' for c in three)} = {three.sum():.2f} / {three.sum() / N:.2f}")
assert round(three.sum() / N, 2) == round(average[top], 2) and answer[top]
p(f"{day(nxt)}: the rule held Tesla, whose return was", f"{100 * ret.TSLA[nxt]:+.2f}%")
window = ten[N:]                              # days of the table on which the rule had an answer
p("days of the table with an answer from the day before / first / last", f"{len(window)} / {day(window[0])} / {day(window[-1])}")
p("of those, days the rule held Tesla", f"{int(held[window].sum())}: {', '.join(day(d) for d in window[held[window]])}")
rule_ten = (1 + rule[window]).prod() - 1
tesla_ten = close[ten[-1]] / close[ten[N - 1]] - 1
p(f"{day(window[0])} to {day(window[-1])}: the rule / Tesla held every day", f"{rule_ten:+.1%} / {tesla_ten:+.1%}")
assert abs((1 + ret.TSLA[window]).prod() - 1 - tesla_ten) < 1e-12

# ---------------------------------------------------------------- the year ----
print("\n== the year: the rule tested on every day ==")
p("first close / last close / number of closes / number of daily returns", f"{long_day(px.index[0])} / {long_day(px.index[-1])} / {len(px)} / {len(ret)}")
p("Tesla's first close / last close", f"{close.iloc[0]:.2f} / {close.iloc[-1]:.2f}")
decided = held[average.shift(1).reindex(ret.index).notna()]   # days whose day before has an average
p("days with an answer from the day before / held Tesla / held cash", f"{len(decided)} / {int(decided.sum())} / {len(decided) - int(decided.sum())}")
assert int(held.sum()) == int(decided.sum())
p("days in cash, the days with no answer yet included / of", f"{len(held) - int(held.sum())} / {len(held)} ({1 - held.mean():.1%})")
changes = int((held.astype(int).diff().abs()).sum())          # the first day is cash, so every entry is counted
p("times the rule changed between cash and Tesla (each one a trade)", changes)

total = {"Tesla": close.iloc[-1] / close.iloc[0] - 1, "rule": (1 + rule).prod() - 1, "market": px.SPY.iloc[-1] / px.SPY.iloc[0] - 1}
pct = {k: round(100 * v, 1) for k, v in total.items()}       # the post shows yearly returns to one decimal
for k in total:
    p(f"{k}: return for the year / what {START} dollars became", f"{pct[k]:+.1f}% / {START * (1 + total[k]):.2f}")
p("the rule minus Tesla held every day, in percentage points", f"{pct['rule'] - pct['Tesla']:+.1f}")
assert abs((1 + ret.TSLA).prod() - 1 - total["Tesla"]) < 1e-12

# ------------------------------------------------------- two and twenty ----
print("\n== scenario: two and twenty on a fund whose return before fees is one of the returns above ==")
MGMT, SHARE = 2.0, 0.20


def fees(r):
    """Percent of the money: the incentive fee is 20% of the return above the 2%, never negative."""
    incentive = round(SHARE * max(r - MGMT, 0.0), 2)
    return incentive, round(MGMT + incentive, 2)


for name in ("market", "Tesla", "rule"):
    r = pct[name]
    incentive, whole = fees(r)
    part = f"{100 * whole / r:.1f}%" if r > 0 else "no gain"
    p(f"a fund with the return of {name}: return / incentive fee / whole fee / investor's return / manager's part",
      f"{r:+.1f} / {incentive:.2f} / {whole:.2f} / {r - whole:+.2f} / {part}")
assert fees(pct["Tesla"]) == (0.78, 2.78) and fees(pct["market"]) == (3.90, 5.90) and fees(pct["rule"]) == (0.0, 2.0)
assert fees(4.0) == (0.4, 2.4) and fees(10.0) == (1.6, 3.6)   # the two examples of the cited source
incentive, whole = fees(15.0)
p("a year of +15%, the series index's example: whole fee / manager's part", f"{whole:.2f} / {100 * whole / 15:.1f}%")

# ------------------------------------------------------- judged three ways ----
print("\n== scenario: a fund that held Tesla every day, a fund that ran the rule, against the market ==")
daily = pd.DataFrame({"Tesla": ret.TSLA, "rule": rule, "market": ret.SPY})
mean = (100 * YEAR * daily.mean()).round(1)                  # average return a year, percent
vol = (100 * np.sqrt(YEAR) * daily.std()).round(1)           # volatility a year, percent
sharpe = np.sqrt(YEAR) * daily.mean() / daily.std()          # risk-free rate zero, as the Sharpe post takes it
for k in daily:
    against = f"{pct[k] - pct['market']:+.1f}" if k != "market" else "the benchmark"
    p(f"{k}: return / against the benchmark (points) / average a year / volatility / Sharpe ratio",
      f"{pct[k]:+.1f}% / {against} / {mean[k]:+.1f}% / {vol[k]:.1f}% / {sharpe[k]:.2f}")
    assert f"{mean[k] / vol[k]:.2f}" == f"{sharpe[k]:.2f}"   # the post's division of the shown digits
    assert abs(100 * (total[k] - total["market"]) - (pct[k] - pct["market"])) < 0.1
p("Tesla's volatility divided by the market's", f"{vol['Tesla'] / vol['market']:.1f}")
p("Tesla scenario fund after fees: investor's return / the market's return", f"{pct['Tesla'] - fees(pct['Tesla'])[1]:+.2f}% / {pct['market']:+.1f}%")

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.8))
value = START * (1 + daily).cumprod()
value.loc[px.index[0]] = START                # every line starts at 100 dollars on the first close
value = value.sort_index()
lines = [("Tesla", cs.MAROON, "Tesla held every day (dollars)"),
         ("rule", cs.PURPLE, "the rule: Tesla on some days, cash on the others (dollars)"),
         ("market", cs.BLUE, "the market fund, the benchmark (dollars)")]
for k, colour, label in lines:
    ax.plot(value.index, value[k], color=colour, lw=1.8, label=label)
last = value.index[-1]
for k, text in [("market", "the market fund"), ("Tesla", "Tesla"), ("rule", "the rule")]:
    cs.note(ax, f"{text}: {value[k][last]:.2f}", (last, value[k][last]), (12, 0))
    assert abs(value[k][last] - START * (1 + total[k])) < 1e-9
ax.set_xlim(right=last + pd.Timedelta(days=92))              # room for the three end labels
ax.spines["bottom"].set_bounds(ax.get_xlim()[0], mdates.date2num(last))   # the axis ends on the last day of prices
ax.set_xticks(pd.date_range("2025-09-01", last, freq="2MS"))  # no tick after the last day of prices
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_xlabel("Date")
ax.set_ylabel(f"Value of {START} dollars (dollars)")
cs.title(ax, f"What {START} dollars became, {long_day(px.index[0])} to {long_day(px.index[-1])}")
ax.legend()
cs.save(fig, OUT / "year.svg")
print()
for k in value:
    p(f"chart, {k}: lowest / highest / last value in dollars", f"{value[k].min():.2f} / {value[k].max():.2f} / {value[k][last]:.2f}")
