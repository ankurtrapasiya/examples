# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Evaluating a strategy: where the return came from".

One company: Google (GOOGL) against the market, measured by SPY, a fund that tracks the S&P 500.
One written rule, an example for splitting a return: hold Google on the day after a close above
the average of the last five closes, and cash on the other days. One company and one year cannot
show that a rule works or that it fails.
Prices: one year of adjusted closes to 6 November 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/evaluating-a-strategy-where-return-came-from/evaluate.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("evaluating-a-strategy-where-return-came-from")
WINDOW = 5   # closes in the average


def p(label, value):
    print(f"{label:<74} {value}")


def line(y, x):
    """Slope and intercept of the least-squares line of y on x."""
    beta = y.cov(x) / x.var()
    return beta, y.mean() - beta * x.mean()


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
ret = (px / px.shift(1) - 1) * 100
average = px.GOOGL.rolling(WINDOW).mean()
held = (px.GOOGL > average)[average.notna()].shift(1)   # 1 on a day after a close above the average, 0 in cash
year = pd.DataFrame({"market": ret.SPY, "google": ret.GOOGL, "held": held.astype(float)}).dropna()
year["rule"] = year.held * year.google        # cash returns zero
year["active"] = year.rule - year.google      # the rule minus its benchmark, Google held on every day
n = len(year)
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
ten = year.tail(10)
t = ten.round(2)                     # the returns as Table 1 shows them
start = px.index[-11]
p(f"{day(start)}: Google close (the day before the ten)", f"{px.GOOGL[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: Google close, return / rule holds, return / market return / active",
      f"{px.GOOGL[d]:.2f} {t.google[d]:+.2f} / {'Google' if ten.held[d] else 'cash'} {t.rule[d] + 0:+.2f} / {t.market[d]:+.2f} / {t.active[d] + 0:+.2f}")
read = ten.index[8]                  # the day the post reads
five = px.GOOGL[:read].iloc[-6:-1]   # the five closes up to the day before
p(f"{day(read)}: the five closes before it", " ".join(f"{c:.2f}" for c in five))
p(f"{day(read)}: their sum / average / the last of them", f"{five.sum():.2f} / {five.mean():.2f} / {five.iloc[-1]:.2f}")
p(f"{day(read)}: Google's close the day before / that day / return", f"{five.iloc[-1]:.2f} / {px.GOOGL[read]:.2f} / {t.google[read]:+.2f}%")
p("first day of the ten whose five closes are all in the table", day(px.index[-11 + WINDOW]))
p("ten days: days in Google / in cash", f"{int(ten.held.sum())} / {int((ten.held == 0).sum())}")
p("ten days: sum of Google's returns / the rule's / the active returns", f"{t.google.sum():+.2f} / {t.rule.sum():+.2f} / {t.active.sum():+.2f}")
p("ten days: Google's returns on the cash days add up to", f"{t.google[ten.held == 0].sum():+.2f}")
p(f"ten days: Google's close on {day(start)} / on {day(ten.index[-1])} / price change", f"{px.GOOGL[start]:.2f} / {px.GOOGL.iloc[-1]:.2f} / {(px.GOOGL.iloc[-1] / px.GOOGL[start] - 1) * 100:+.2f}%")
p("the same three sums before the rows are rounded", f"{ten.google.sum():+.3f} / {ten.rule.sum():+.3f} / {ten.active.sum():+.3f}")
assert all(abs(t[c].sum() - ten[c].sum()) < 0.02 for c in ["google", "rule", "active"])   # the post adds the rows as Table 1 shows them
assert round(t.rule.sum() - t.google.sum(), 2) == round(t.active.sum(), 2)

# ---------------------------------------------------------------- the year ----
print("\n== the year: sums of daily returns in percent ==")
s = year[["market", "google", "rule", "active"]].sum().round(2)
first = px.index[px.index.get_loc(year.index[0]) - 1]
p("first / last day of the rule / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {n}")
p("days in Google / in cash", f"{int(year.held.sum())} / {int((year.held == 0).sum())}")
p("sum: the market / Google held on every day / the rule", f"{s.market:+.2f} / {s.google:+.2f} / {s.rule:+.2f}")
p("the rule behind the market / Google behind the market / the rule behind Google",
  f"{s.market - s.rule:.2f} / {s.market - s.google:.2f} / {s.google - s.rule:.2f}")
p("active return: the rule's sum minus Google's", f"{s.rule - s.google:+.2f} (unrounded {year.active.sum():+.4f})")
p("Google's returns on the cash days / on the days in Google add up to", f"{year.google[year.held == 0].sum():+.2f} / {year.google[year.held == 1].sum():+.2f}")
p(f"Google's close on {day(first)} {first.year} / on {day(px.index[-1])} / price change", f"{px.GOOGL[first]:.2f} / {px.GOOGL.iloc[-1]:.2f} / {(px.GOOGL.iloc[-1] / px.GOOGL[first] - 1) * 100:+.2f}%")
# Compounded, the two methods disagree: money left in the rule, nothing added or taken out.
grown = lambda r: round(((1 + r / 100).prod() - 1) * 100, 2)
assert grown(year.google) == round((px.GOOGL.iloc[-1] / px.GOOGL[first] - 1) * 100, 2)   # compounding the returns is the price change
p("compounded: the rule / Google / the rule ahead of Google", f"{grown(year.rule):+.2f}% / {grown(year.google):+.2f}% / {grown(year.rule) - grown(year.google):.2f}")
p("changes of what the rule holds (the first purchase included)", int(year.held.diff().abs().fillna(year.held).sum()))
assert round(s.market - s.rule, 2) == round((s.market - s.google) + (s.google - s.rule), 2)
assert abs(year.active.sum() + year.google[year.held == 0].sum()) < 1e-9   # the active return is made on the cash days only

gap = year.active.cumsum()           # the rule's sum so far minus Google's
p("the rule furthest behind Google (day) / furthest ahead (day)", f"{gap.min():+.2f} ({day(gap.idxmin())} {gap.idxmin().year}) / {gap.max():+.2f} ({day(gap.idxmax())} {gap.idxmax().year})")

# ---------------------------------------------------------------- the line ----
print("\n== the line against the market, fitted on the year ==")
fit = {}
for name in ["rule", "google"]:
    beta, alpha = line(year[name], year.market)
    part, rest = round(beta * year.market.sum(), 2), round(alpha * n, 2)
    fit[name] = (beta, alpha, part, rest)
    p(f"{name}: beta / market's part = beta x market's sum / the rest / sum", f"{beta:.3f} / {beta:.3f} x {s.market:.2f} = {round(beta, 3) * s.market:.2f} / {rest:+.2f} / {part + rest:.2f}")
    p(f"{name}: alpha in percent a day = the rest / {n} days", f"{rest / n:+.4f} (fitted {alpha:+.4f})")
    assert round(round(beta, 3) * s.market, 2) == part and round(part + rest, 2) == s[name]
    assert round(rest / n, 4) == round(alpha, 4)
    leftover = year[name] - (alpha + beta * year.market)
    assert abs(leftover.sum()) < 1e-9   # the leftovers of the fitted days add up to zero
beta = fit["rule"][0]
part = round(round(beta, 3) * t.market[read], 2)
p(f"{day(read)}: market / market's part / the rest / the rule's return", f"{t.market[read]:+.2f} / {part:+.2f} / {t.rule[read] - part:+.2f} / {t.rule[read]:+.2f}")
assert part == round(beta * ten.market[read], 2) and round(t.rule[read] - part, 2) == round(ten.rule[read] - beta * ten.market[read], 2)
p("the rule minus Google: sum / market's part / the rest, from the rounded rows",
  f"{s.rule - s.google:+.2f} / {fit['rule'][2] - fit['google'][2]:+.2f} / {fit['rule'][3] - fit['google'][3]:+.2f}")
assert round((fit["rule"][2] - fit["google"][2]) + (fit["rule"][3] - fit["google"][3]), 2) == round(s.rule - s.google, 2)

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
run = year[["rule", "google", "market"]].cumsum()
ax.plot(run.index, run.rule, color=cs.MAROON, lw=2, label=minus(f"the rule, ends at {s.rule:+.2f}%"))
ax.plot(run.index, run.google, color=cs.BLUE, lw=1.6, label=minus(f"Google held on every day, ends at {s.google:+.2f}%"))
ax.plot(run.index, run.market, color=cs.GREY, lw=1.5, label=minus(f"the market, ends at {s.market:+.2f}%"))
low, high = gap.idxmin(), gap.idxmax()
cs.note(ax, f"{day(low)}: the rule is\n{-gap.min():.2f} points behind Google", (low, run.rule[low]), (8, 104))
cs.note(ax, f"{day(high)}: the rule is\n{gap.max():.2f} points ahead of Google", (high, run.rule[high]), (8, -84))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Trading day")
ax.set_ylabel("Sum of the daily returns so far (%)")
cs.title(ax, f"The sum of the daily returns, {year.index[0]:%-d %B %Y} to {year.index[-1]:%-d %B %Y}")
ax.legend()
cs.save(fig, OUT / "sums.svg")
