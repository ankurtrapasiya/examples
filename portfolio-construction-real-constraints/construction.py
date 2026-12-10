# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Portfolio construction: the frontier meets the real constraints".

Three companies: Apple (AAPL), Nvidia (NVDA) and Netflix (NFLX).
Prices: one year of closes, adjusted for share splits and dividends, to 4 November 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py
and kept in prices.csv next to this file, so the numbers never move.
Arithmetic on named weights only: no optimiser and no search over weights.
Run:  uv run examples/portfolio-construction-real-constraints/construction.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("portfolio-construction-real-constraints")
LIMIT = 0.40      # position limit: no position larger than 40% of the portfolio (chosen)
COST = 0.0005     # cost rate: 0.05% of the dollars traded (assumed)
NAMES = {"AAPL": "Apple", "NVDA": "Nvidia", "NFLX": "Netflix"}


def p(label, value):
    print(f"{label:<72} {value}")


def pct(w, d=1):
    return "  ".join(f"{n} {100 * x:+.{d}f}%" for n, x in w.items())


def position_limit(w, top):
    """No position larger than `top`: cut each larger one to the limit, then scale the positions
    still below it up, in proportion, to use the money that was freed. Repeat if one of them goes
    above the limit. With too few positions some money stays not invested."""
    w = w.copy()
    while (w.abs() > top + 1e-12).any():        # 1e-12: decimal fractions are not exact
        over = w.abs() > top
        w[over] = top * np.sign(w[over])
        free = (w.abs() < top) & (w != 0)
        if free.any():
            w[free] *= (1 - w[~free].abs().sum()) / w[free].abs().sum()
    return w


def no_short(w):
    """No negative weight: each one becomes zero, and the others are scaled up to add up to 100%."""
    w = w.clip(lower=0)
    return w / w.sum()


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2).rename(columns=NAMES)
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks
ten = px.tail(11)                       # the day before, then the last ten days

# ------------------------------------------------------------ the ten days ----
print("== Table 1: closes in dollars, the day before the ten days and their last day ==")
for d in ten.index[[0, -1]]:            # the post's table: only these two closes feed its numbers
    p(day(d), "  ".join(f"{n} {ten[n][d]:.2f}" for n in ten.columns))
forecast = ((ten.iloc[-1] / ten.iloc[0] - 1) * 100).round(2)   # the rule's input, in percent
p("return over the ten days = the forecast (%)", "  ".join(f"{n} {x:+.2f}" for n, x in forecast.items()))

# ------------------------------------------------------------ sizing rules ----
print("\n== sizing rules on the three forecasts ==")
w_equal = np.sign(forecast) / len(forecast)
w_rule = forecast / forecast.abs().sum()
p("sum of the sizes of the forecasts", f"{forecast.abs().sum():.2f}")
p("equal weight, in the forecast's direction", pct(w_equal))
p("weight by forecast", pct(w_rule))
assert abs(w_rule.abs().sum() - 1) < 1e-12 and abs(w_equal.abs().sum() - 1) < 1e-12

# ------------------------------------------------------------------ limits ----
print("\n== limits on the weights by forecast ==")
rows = {
    "the rule, no limit": w_rule,
    f"position limit of {LIMIT:.0%}": position_limit(w_rule, LIMIT),
    "no short selling": no_short(w_rule),
    "both limits": position_limit(no_short(w_rule), LIMIT),
}
for name, w in rows.items():
    p(name, f"{pct(w)}   sum of sizes {100 * w.abs().sum():.1f}%   not invested {abs(100 * (1 - w.abs().sum())):.1f}%")
    assert w.abs().max() <= LIMIT + 1e-12 or "position" not in name and "both" not in name
w_cap, w_long, w_both = rows[f"position limit of {LIMIT:.0%}"], rows["no short selling"], rows["both limits"]
longs = forecast[forecast > 0]
p("excess cut from Nvidia's short position (points)", f"{100 * (abs(w_rule['Nvidia']) - LIMIT):.1f}")
p("sum of the two positive forecasts", f"{longs.sum():.2f}")
p("position limit: 60 x forecast / that sum", "  ".join(f"{n} {60 * x / longs.sum():.1f}" for n, x in longs.items()))
p("no short selling: 100 x forecast / that sum", "  ".join(f"{n} {100 * x / longs.sum():.1f}" for n, x in longs.items()))
assert np.allclose(w_cap[longs.index], 0.6 * longs / longs.sum()) and np.allclose(w_long[longs.index], longs / longs.sum())
assert np.allclose(w_both, [LIMIT, 0, LIMIT])
w50 = position_limit(w_long, 0.50)
assert np.allclose(w50, [0.5, 0, 0.5])
# self-check of the limit on four made-up weights: two passes are needed, and the sizes still add up to 100%
assert np.allclose(position_limit(pd.Series([0.5, 0.3, 0.15, 0.05]), 0.35), [0.35, 0.35, 0.225, 0.075])
p("no short selling, then a position limit of 50%", f"{pct(w50)}   not invested {abs(100 * (1 - w50.abs().sum())):.1f}%")
p("  excess cut from Netflix (points)", f"{100 * (round(w_long['Netflix'], 3) - 0.50):.1f}")

# ------------------------------------------- the diversification floor ----
print("\n== the year: the diversification floor, sigma x sqrt(rho) ==")
r = (px / px.shift(1) - 1).dropna() * 100            # daily returns in percent
vol, corr = r.std(), r.corr()
pairs = [corr.iloc[i, j] for i in range(3) for j in range(i + 1, 3)]
sigma, rho = round(vol.mean(), 2), round(np.mean(pairs), 3)   # three decimals: at two the floor's last digit changes
p("first / last day of returns / number of days", f"{r.index[0]:%d %B %Y} / {r.index[-1]:%d %B %Y} / {len(r)}")
p("daily volatility of each company (%)", "  ".join(f"{k} {v:.2f}" for k, v in vol.items()))
p("average of the three volatilities (%)", f"{vol.mean():.2f}")
p("the three correlations / their average", f"{pairs[0]:+.2f} {pairs[1]:+.2f} {pairs[2]:+.2f} / {np.mean(pairs):.3f}")
p(f"floor with very many stocks: {sigma} x sqrt({rho})", f"{np.sqrt(rho):.4f}, {sigma * round(np.sqrt(rho), 4):.2f}")
p(f"floor if the correlation were 0.5: {sigma} x sqrt(0.5)", f"{np.sqrt(0.5):.4f}, {sigma * round(np.sqrt(0.5), 4):.2f}")

# ---------------------------------------------------------------- leverage ----
print("\n== $10,000 in each company at the close of 21 October, held for the ten days ==")
start = pd.Series(10_000.0, index=px.columns)
now = (start * ten.iloc[-1] / ten.iloc[0]).round(2)
total = now.sum()
p("dollars on 4 November / total", "  ".join(f"{k} {v:,.2f}" for k, v in now.items()) + f" / {total:,.2f}")
loss = total - start.sum()
p("gain or loss in dollars / in percent of the $30,000", f"{loss:+,.2f} / {100 * loss / start.sum():+.2f}%")
lev = round(1.5 * round(loss, 2), 2)   # the post's step: 1.5 times the loss, from the loss to the cent
p("with $15,000 borrowed, $15,000 in each: weights add up to", f"{45_000 / 30_000:.0%}")
p("  1.5 x the loss", f"1.5 x {abs(loss):,.2f} = {abs(lev):,.2f}")
p("  gain or loss in dollars / in percent of its own $30,000", f"{lev:+,.2f} / {100 * lev / start.sum():+.2f}%")
p("  worth on 4 November: $45,000 plus the gain or loss", f"{45_000 + lev:,.2f}")

# ---------------------------------------------------------------- turnover ----
print("\n== turnover on 4 November, from the weights the ten days left ==")
current = (now / total).round(3)                # weights to one decimal of a percent, as the post shows them
p("weights now, after the ten days and no trade", pct(current))
assert abs(current.sum() - 1) < 1e-9
targets = {"a third in each again (rebalancing)": pd.Series(1 / 3, index=px.columns), "the rule with both limits": w_both, "the rule with no limit": w_rule}
for name, target in targets.items():
    change = target.round(3) - current
    turn = round(change.abs().sum(), 3)         # turnover: the sum of the sizes of the changes in weight
    p(name, f"changes {pct(change)}")
    p("  turnover / dollars traded / cost at 0.05%", f"{100 * turn:.1f}% / {turn * total:,.2f} / ${COST * round(turn * total, 2):.2f}")

# ---------------------------------------------- the year: weights move ----
print("\n== the year: a third in each on the first day, no trade after ==")
value = px / px.iloc[0] / 3                    # what a third of one dollar in each company is worth
drift = value.div(value.sum(axis=1), axis=0)
p("first day / last day", f"{px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("price change over the year (%)", "  ".join(f"{k} {100 * (v - 1):+.1f}" for k, v in (px.iloc[-1] / px.iloc[0]).items()))
p("weights on the last day", pct(drift.iloc[-1]))
top = drift.idxmax(axis=1)
above = drift.max(axis=1) > LIMIT
first_above = above.idxmax()
p(f"first close with a weight above {LIMIT:.0%}", f"{first_above:%d %B %Y}: {top[first_above]} {100 * drift.max(axis=1)[first_above]:.1f}%")
later = drift["Apple"][first_above:].iloc[1:]
p(f"later closes with Apple's weight at or below {LIMIT:.0%}, with no trade", f"{(later <= LIMIT).sum()} of {len(later)}")

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
for name, colour in zip(drift.columns, [cs.MAROON, cs.BLUE, cs.GREEN]):
    ax.plot(drift.index, 100 * drift[name], color=colour, lw=2, label=f"{name}'s weight")
ax.axhline(100 * LIMIT, color=cs.GREY, lw=1.5, ls="--", label=f"a position limit of {LIMIT:.0%}")
last = drift.index[-1]
cs.note(ax, f"{day(first_above)}: Apple's weight first closes above 40%", (first_above, 100 * drift["Apple"][first_above]), (-12, 22))
cs.note(ax, f"{day(last)}: Apple {100 * drift['Apple'][last]:.1f}%", (last, 100 * drift["Apple"][last]), (-14, 16))
cs.note(ax, f"{day(last)}: Netflix {100 * drift['Netflix'][last]:.1f}%", (last, 100 * drift["Netflix"][last]), (-14, -16))
ax.set_ylim(15, 52)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Trading day, 5 November 2025 to 4 November 2026")
ax.set_ylabel("Weight in the portfolio (%)")
cs.title(ax, "A third in each company and no trade: the weights for a year")
ax.legend()
cs.save(fig, OUT / "weights-move.svg")
