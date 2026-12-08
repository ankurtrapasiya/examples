# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "What is quantitative finance?".

Part 1 uses made-up round numbers for a few well-known names, so every number can be redone by
hand: a written rule, a return split into the market's part and the rest, the fee of two and
twenty, three ways to judge a fund, leverage, and the exposure of a 130/30 fund.
Part 2 judges one portfolio three ways on the blog data (five tickers, 2020-2025).
Run:  uv run examples/what-is-quantitative-finance/quant.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("what-is-quantitative-finance")
K = np.sqrt(md.TRADING_DAYS)


def p(label, value):
    print(f"{label:<78} {value}")


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: a written rule on WMT ==")
N_DAYS, DOLLARS = 5, 10_000
p("the rule: days in the average / dollars held when the rule says hold", f"{N_DAYS} / {DOLLARS:,}")
weeks = {"week A": [96.0, 98.0, 97.0, 101.0, 103.0], "week B": [103.0, 102.0, 100.0, 98.0, 97.0]}
for name, closes in weeks.items():
    avg, last = sum(closes) / N_DAYS, closes[-1]
    p(f"{name}: closes / their average / Friday's close / the rule says",
      f"{' '.join(f'{c:.0f}' for c in closes)} / {avg:.1f} / {last:.0f} / {'hold' if last > avg else 'cash'}")
assert sum(weeks["week A"]) / 5 == 99.0 and sum(weeks["week B"]) / 5 == 100.0

print("\n== made-up: DIS, the market's part of a return and the rest ==")
beta, r_mkt, r_dis = 1.2, 0.10, 0.15
p("beta / market return / DIS return", f"{beta} / {r_mkt:+.0%} / {r_dis:+.0%}")
p("the market's part: beta x market return", f"{beta * r_mkt:+.0%}")
p("the rest (alpha), in percentage points", f"{100 * (r_dis - beta * r_mkt):+.0f}")
p("DIS return minus the market's return, in percentage points", f"{100 * (r_dis - r_mkt):+.0f}")

print("\n== made-up: two and twenty on each 100 dollars in a fund ==")
MGMT, INCENTIVE = 0.02, 0.20


def fee(r):
    """2% of the money, plus 20% of the return above that 2% (no second part in a poor year)."""
    return MGMT + INCENTIVE * max(r - MGMT, 0.0)


for label, r in [("good year", 0.15), ("small year", 0.03), ("bad year", -0.10)]:
    f = fee(r)
    part = f"{f / r:.1%}" if r > 0 else "no gain to divide"
    p(f"{label}: return before fees / 2% fee / 20% fee / whole fee / investor's return / manager's part of the gain",
      f"{r:+.0%} / {MGMT:.2%} / {f - MGMT:.2%} / {f:.2%} / {r - f:+.2%} / {part}")
assert round(fee(0.15), 4) == 0.046 and round(fee(0.03), 4) == 0.022 and fee(-0.10) == 0.02
after_bad = 100 * (1 - 0.10 - fee(-0.10))
p("high-water mark: 100 dollars after the bad year and its fee", f"{after_bad:.2f}")
p("then +10% before fees: value / still below the high-water mark of 100", f"{after_bad * 1.10:.2f} / {after_bad * 1.10 < 100}")

print("\n== made-up: one fund judged three ways against an index ==")
RF = 0.03
judged = {"fund": (0.11, 0.08), "index": (0.15, 0.20)}          # return, volatility
for name, (ret, vol) in judged.items():
    p(f"{name}: return / volatility / Sharpe ratio = (return - {RF:.0%}) / volatility", f"{ret:+.0%} / {vol:.0%} / {(ret - RF) / vol:.2f}")
p("fund minus index, in percentage points", f"{100 * (judged['fund'][0] - judged['index'][0]):+.0f}")

print("\n== made-up: leverage on NFLX ==")
own, borrowed = 100.0, 100.0
for move in (0.10, -0.10):
    gain = (own + borrowed) * move
    p(f"own {own:.0f}, borrowed {borrowed:.0f}, price {move:+.0%}: gain in dollars / in percent of own money", f"{gain:+.0f} / {gain / own:+.0%}")
p("30 dollars borrowed for each 1 of own money: fall in price that loses all of the own money (1/31)", f"{1 / 31:.2%}")

print("\n== made-up: a 130/30 fund with 100 million dollars of capital ==")
capital = 100.0
book = pd.Series({"AAPL": 50.0, "MSFT": 45.0, "CVX": 35.0, "F": -18.0, "TSLA": -12.0})   # millions; minus = short
w = book / capital
for t in book.index:
    p(f"{t}: position in millions / weight", f"{book[t]:+.0f} / {w[t]:+.2f}")
long_, short_ = w[w > 0].sum(), -w[w < 0].sum()
p("long exposure / short exposure", f"{long_:.0%} / {short_:.0%}")
p("net exposure (long minus short) = sum of the weights", f"{long_ - short_:.0%} = {w.sum():.2f}")
p("gross exposure (long plus short) = sum of the absolute weights", f"{long_ + short_:.0%} = {w.abs().sum():.2f}")
assert round(w.sum(), 9) == 1.0 and round(w.abs().sum(), 9) == 1.6
side = np.sign(book)
cases = {"every share falls 10%": pd.Series(-0.10, index=book.index),
         "longs rise 10%, shorts fall 10%": 0.10 * side,
         "longs fall 10%, shorts rise 10%": -0.10 * side}
for name, move in cases.items():
    pnl = book * move                                              # a short gains when its share falls
    p(f"{name}: gain on longs / on shorts / total, in millions / in percent of capital / a long-only fund",
      f"{pnl[book > 0].sum():+.1f} / {pnl[book < 0].sum():+.1f} / {pnl.sum():+.1f} / {pnl.sum() / capital:+.0%} / {move[book > 0].mean():+.0%}")

# ------------------------------------------------------- part 2: real data ----
px = md.prices()
r = md.daily_returns(px)
years = (px.index[-1] - px.index[0]).days / 365.25
p("\nprices: closes / daily returns / first day / last day / years",
  f"{len(px):,} / {len(r):,} / {px.index[0]:%-d %B %Y} / {px.index[-1]:%-d %B %Y} / {years:.2f}")

print("\n== worked example: five tickers kept at 20% each, against SPY ==")
START = 10_000
five = r.mean(axis=1)                       # each day every ticker is 20% of the money again
spy = r["SPY"]


def judge(x):
    value = (1 + x).cumprod()
    dd = value / value.cummax() - 1
    return {"total": value.iloc[-1] - 1, "end": START * value.iloc[-1], "mean": md.TRADING_DAYS * x.mean(),
            "vol": K * x.std(), "sharpe": K * x.mean() / x.std(), "mdd": dd.min(), "low": dd.idxmin(), "value": value}


j5, js = judge(five), judge(spy)
for name, j in (("five tickers", j5), ("SPY", js)):
    p(f"{name}: 10,000 dollars became / return", f"{j['end']:,.0f} / {j['total']:+.1%}")
    p(f"{name}: average return a year / volatility a year / Sharpe ratio", f"{j['mean']:.2%} / {j['vol']:.2%} / {j['sharpe']:.2f}")
    p(f"{name}: maximum drawdown / the day of its low", f"{j['mdd']:.1%} / {j['low']:%-d %B %Y}")
p("return against the benchmark: five tickers minus SPY, in percentage points", f"{100 * (j5['total'] - js['total']):+.1f}")
p("average return a year: five tickers minus SPY, in percentage points", f"{100 * (j5['mean'] - js['mean']):+.2f}")
assert f"{j5['mean'] / j5['vol']:.2f}" == f"{j5['sharpe']:.2f}"
rf_day = 1.02 ** (1 / md.TRADING_DAYS) - 1                         # 2% a year, as the Sharpe post takes it
p("SPY: Sharpe ratio with a risk-free rate of 2% a year taken off", f"{K * (spy - rf_day).mean() / spy.std():.2f}")
held = (px / px.iloc[0]).mean(axis=1)                              # 20% each on the first day, never reset
p("five tickers bought once at 20% each and never reset: 10,000 dollars became / return", f"{START * held.iloc[-1]:,.0f} / {held.iloc[-1] - 1:+.1%}")
assert held.iloc[-1] > j5["value"].iloc[-1]                        # the daily reset sold what rose
own = px.iloc[-1] / px.iloc[0] - 1
p("each ticker held alone, return", " / ".join(f"{t} {own[t]:+.1%}" for t in px.columns))
no_nvda = judge(r.drop(columns="NVDA").mean(axis=1))
p("without NVDA, four tickers kept at 25% each: return / Sharpe ratio", f"{no_nvda['total']:+.1%} / {no_nvda['sharpe']:.2f}")
j21 = judge(five.loc["2021":])
p("the same five from 2021 (the period of the evaluating post): return / Sharpe ratio", f"{j21['total']:+.1%} / {j21['sharpe']:.2f}")
p("return from 2020 minus return from 2021, in percentage points", f"{100 * (j5['total'] - j21['total']):+.1f}")

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "What 10,000 dollars became, January 2020 to October 2025")
for j, col, lab in ((j5, cs.MAROON, "five tickers kept at 20% each (dollars)"), (js, cs.BLUE, "SPY, the benchmark (dollars)")):
    ax.plot(j["value"].index, START * j["value"].values, color=col, label=lab)
cs.note(ax, f"five tickers: {j5['end']:,.0f}", (r.index[-1], j5["end"]), (-8, 8))
cs.note(ax, f"SPY: {js['end']:,.0f}", (r.index[-1], js["end"]), (-8, 8))
low = j5["low"]
cs.note(ax, f"{low:%-d %B %Y}: five tickers {abs(j5['mdd']):.1%} below their high", (low, START * j5["value"][low]), (22, -16))
ax.set_xlim(right=r.index[-1] + pd.Timedelta(days=15))            # the axis ends with the data; 15 days keep the end dots whole
ax.set_ylim(0, 1.14 * START * j5["value"].max())                   # room for the end label above the line
ax.set_xlabel("Date")
ax.set_ylabel("Value of 10,000 dollars (dollars)")
ax.legend()
cs.save(fig, OUT / "value.svg")
