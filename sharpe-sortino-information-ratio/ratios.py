# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Sharpe, Sortino and information ratio: return per unit of risk".

One company: Morgan Stanley (MS) against the market, measured by SPY, a fund that tracks the S&P 500.
Prices: one year of closes, adjusted for dividends, to 2 October 2026, the last trading day before
the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in
prices.csv next to this file, so the numbers never move. The risk-free rate is zero throughout.
Run:  uv run examples/sharpe-sortino-information-ratio/ratios.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("sharpe-sortino-information-ratio")
K = np.sqrt(252)                     # a daily ratio times this is a yearly ratio


def p(label, value):
    print(f"{label:<70} {value}")


def downside(r, target=0.0):
    """Downside deviation: root of the mean squared shortfall below the target, over all days."""
    return np.sqrt((np.minimum(r - target, 0) ** 2).mean())


def drawdown(close):
    """Each day's distance below the highest close so far, in percent."""
    return (close / close.cummax() - 1) * 100


def fall(close):
    """The largest fall from a high: high, low, depth, first day back at the high (or None)."""
    dd = drawdown(close)
    low = dd.idxmin()
    high = close[:low].idxmax()
    back = close[low:][close[low:] >= close[high]]
    return high, low, dd.min(), (back.index[0] if len(back) else None)


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
year = ((px / px.shift(1) - 1).dropna() * 100).rename(columns={"SPY": "market", "MS": "ms"})
last = year.index.get_loc(pd.Timestamp("2025-11-28"))
# The post's table: ten days with rises and falls and a positive mean. Its returns are used as the
# table shows them, to two decimals, so every ten-day number can be redone from the table by hand.
ten = year.iloc[last - 9:last + 1].round(2)
closes = px.loc[px.index[px.index.get_loc(ten.index[0]) - 1]:ten.index[-1]]   # eleven closes
day = lambda d: f"{d.day} {d:%b}"
long = lambda d: f"{d.day} {d:%B %Y}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks
K2 = round(K, 2)                     # root 252 as the post writes it, 15.87

# ------------------------------------------------------------ the question ----
print("== the year: 6 October 2025 to 2 October 2026 ==")
p("first / last close day / number of daily returns", f"{long(px.index[0])} / {long(px.index[-1])} / {len(year)}")
p("first and last close, Morgan Stanley / market", f"{px.MS.iloc[0]:.2f} {px.MS.iloc[-1]:.2f} / {px.SPY.iloc[0]:.2f} {px.SPY.iloc[-1]:.2f}")
became = 100 * px.iloc[-1] / px.iloc[0]
p("100 dollars became, Morgan Stanley / market", f"{became.MS:.2f} / {became.SPY:.2f}")

# ------------------------------------------------------------ the ten days ----
print("\n== ten days: closes in dollars, returns in percent ==")
p(f"{day(closes.index[0])}: market close / Morgan Stanley close (the day before the ten)", f"{closes.SPY.iloc[0]:.2f} / {closes.MS.iloc[0]:.2f}")
for d in ten.index:
    p(f"{day(d)}: market close, return / Morgan Stanley close, return", f"{px.SPY[d]:.2f} {ten.market[d]:+.2f} / {px.MS[d]:.2f} {ten.ms[d]:+.2f}")
d, before = ten.index[4], ten.index[3]
p(f"{day(d)}: Morgan Stanley's close the day before / that day / return", f"{px.MS[before]:.2f} / {px.MS[d]:.2f} / {(px.MS[d] / px.MS[before] - 1) * 100:+.2f}%")
change = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
p("ten days: price change, Morgan Stanley / market", f"{change.MS:+.2f}% / {change.SPY:+.2f}%")
p("ten days: days Morgan Stanley fell / rose", f"{(ten.ms < 0).sum()} / {(ten.ms > 0).sum()}")

print("\n== Sharpe ratio on the ten days (risk-free rate zero) ==")
p("root of 252", f"{K:.2f}")
m, s = ten.ms.mean(), ten.ms.std()
p("Morgan Stanley: sum of the ten returns / mean", f"{ten.ms.sum():.2f} / {m:.3f}")
p("Morgan Stanley: standard deviation of the ten returns", f"{s:.2f}")
p("Morgan Stanley: mean / standard deviation = Sharpe per day", f"{m:.3f} / {s:.2f} = {m / s:.3f}")
p("Morgan Stanley: 15.87 x Sharpe per day = Sharpe per year", f"{K * m / s:.2f}")
mm, ms_ = ten.market.mean(), ten.market.std()
p("market: sum of the ten returns / mean / standard deviation", f"{ten.market.sum():.2f} / {mm:.3f} / {ms_:.3f}")
p("market: Sharpe per day / per year", f"{mm / ms_:.3f} / {K * mm / ms_:.2f}")
p("standard deviation, Morgan Stanley over market", f"{s / ms_:.2f}")
up, down = pd.Timestamp("2025-11-24"), pd.Timestamp("2025-11-20")
p(f"squared distance from the mean: rise of {day(up)} / fall of {day(down)}", f"({ten.ms[up]:+.2f} - {m:.3f})^2 = {(ten.ms[up] - m) ** 2:.2f} / ({ten.ms[down]:+.2f} - {m:.3f})^2 = {(ten.ms[down] - m) ** 2:.2f}")
assert round(ten.ms.sum(), 2) == 2.57 and round(m, 3) == 0.257
assert round(round(m, 3) / round(s, 2), 3) == round(m / s, 3)             # 0.257 / 1.82 = 0.141
assert round(K2 * round(m / s, 3), 2) == round(K * m / s, 2)              # 15.87 x 0.141 = 2.24
assert round(K2 * round(mm, 3) / round(ms_, 3), 2) == round(K * mm / ms_, 2)

print("\n== Sortino ratio on the ten days (target zero) ==")
falls = ten.ms[ten.ms < 0]
p("Morgan Stanley's falls", " ".join(f"{v:+.2f}" for v in falls))
p("their squares / sum of squares", f"{' '.join(f'{v * v:.2f}' for v in falls)} / {(falls ** 2).sum():.2f}")
dd10 = downside(ten.ms)
p("sum of squares / 10 / its root = downside deviation", f"{(falls ** 2).sum() / 10:.3f} / {dd10:.3f}")
p("Morgan Stanley: 15.87 x mean / downside deviation = Sortino per year", f"{K2} x {m:.3f} / {dd10:.3f} = {K * m / dd10:.2f}")
assert round(sum(round(v * v, 2) for v in falls), 2) == round((falls ** 2).sum(), 2) == 13.36
assert round(np.sqrt(13.36 / 10), 3) == round(dd10, 3)
assert round(K2 * round(m, 3) / round(dd10, 3), 2) == round(K * m / dd10, 2)

print("\n== information ratio on the ten days (benchmark: the market) ==")
active = ten.ms - ten.market
for d in ten.index:
    p(f"{day(d)}: Morgan Stanley - market = active return", f"{ten.ms[d]:+.2f} - {ten.market[d]:+.2f} = {active[d]:+.2f}")
am, te = active.mean(), active.std()
p("active return: sum / mean / standard deviation (tracking error)", f"{active.sum():.2f} / {am:.3f} / {te:.2f}")
p("15.87 x mean / tracking error = information ratio per year", f"{K2} x {am:.3f} / {te:.2f} = {K * am / te:.2f}")
assert round(K2 * round(am, 3) / round(te, 2), 2) == round(K * am / te, 2)
assert round(m - mm, 3) == round(am, 3)

print("\n== drawdown on the ten days ==")
dd = drawdown(closes.MS)
for d in closes.index:
    p(f"{day(d)}: close / highest close so far / drawdown", f"{closes.MS[d]:.2f} / {closes.MS[:d].max():.2f} / {dd[d]:+.2f}%")
low = dd.idxmin()
p("largest fall in the eleven closes", f"{closes.MS[:low].max():.2f} to {closes.MS[low]:.2f} = {dd.min():+.2f}% on {day(low)}")
p("closes below the high of the first day", (closes.MS < closes.MS.iloc[0]).sum())
assert round((154.66 / 161.94 - 1) * 100, 2) == round(dd.min(), 2)
assert round((161.76 / 161.94 - 1) * 100, 2) == round(dd[pd.Timestamp("2025-11-25")], 2)
# The same day counted from the first close of the year, as the chart counts it.
before_low = px.MS[:low]
p(f"{day(low)} counted from the start of the year: highest close so far (day) / drawdown", f"{before_low.max():.2f} ({day(before_low.idxmax())}) / {drawdown(px.MS)[low]:+.2f}%")
assert round((154.66 / 166.15 - 1) * 100, 2) == round(drawdown(px.MS)[low], 2)

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
for name in ["ms", "market"]:
    r = year[name]
    p(f"{name}: mean / standard deviation, percent a day", f"{r.mean():.4f} / {r.std():.3f}")
    p(f"{name}: daily ratio / Sharpe ratio", f"{r.mean() / r.std():.4f} / {K * r.mean() / r.std():.2f}")
    p(f"{name}: downside deviation / Sortino ratio", f"{downside(r):.3f} / {K * r.mean() / downside(r):.2f}")
p("Morgan Stanley over market: mean / standard deviation", f"{year.ms.mean() / year.market.mean():.2f} / {year.ms.std() / year.market.std():.2f}")
ya = year.ms - year.market
p("active return: mean / tracking error, percent a day", f"{ya.mean():.4f} / {ya.std():.3f}")
p("information ratio: daily / x root 252", f"{ya.mean() / ya.std():.4f} / {K * ya.mean() / ya.std():.2f}")
for name in ["ms", "market"]:
    r = year[name]
    assert round(K2 * round(r.mean(), 4) / round(r.std(), 3), 2) == round(K * r.mean() / r.std(), 2)
    assert round(K2 * round(r.mean(), 4) / round(downside(r), 3), 2) == round(K * r.mean() / downside(r), 2)
assert round(K2 * round(ya.mean(), 4) / round(ya.std(), 3), 2) == round(K * ya.mean() / ya.std(), 2)

# The Sharpe ratio on every run of ten days in the year.
runs = (K * year.ms.rolling(10).mean() / year.ms.rolling(10).std()).dropna()
p("ten-day Sharpe: lowest (run ends) / highest (run ends)", f"{runs.min():.2f} ({long(runs.idxmin())}) / {runs.max():.2f} ({long(runs.idxmax())})")
p("ten-day Sharpe of the last ten days of the year", f"{runs.iloc[-1]:.2f}")
sortinos = (K * year.ms.rolling(10).mean() / year.ms.rolling(10).apply(downside)).dropna()
best = year.ms[:sortinos.idxmax()].tail(10)
p("ten-day Sortino: highest (run ends) / falls in that run", f"{sortinos.max():.2f} ({long(sortinos.idxmax())}) / {' '.join(f'{v:+.2f}' for v in best[best < 0])}")
p("ten-day Sharpe of Table 1's run, from unrounded returns", f"{runs[ten.index[-1]]:.2f}")
assert round(runs[ten.index[-1]], 2) == round(K * m / s, 2)   # Table 1's run is one of them

print("\n== maximum drawdown over the year ==")
for name, col in [("Morgan Stanley", "MS"), ("market", "SPY")]:
    high, low, depth, back = fall(px[col])
    p(f"{name}: high / low / maximum drawdown", f"{px[col][high]:.2f} on {long(high)} / {px[col][low]:.2f} on {long(low)} / {depth:+.2f}%")
    p(f"{name}: first close back at the high / trading days high to low, low to back, both", f"{long(back)} ({px[col][back]:.2f}) / {len(px[col][high:low]) - 1}, {len(px[col][low:back]) - 1}, {len(px[col][high:back]) - 1}")
    p(f"{name}: last close against the year's highest close", f"{px[col].iloc[-1]:.2f} / {px[col].max():.2f} on {long(px[col].idxmax())} = {drawdown(px[col]).iloc[-1]:+.2f}%")
high, low, depth, back = fall(px.MS)
assert round((151.78 / 186.99 - 1) * 100, 2) == round(depth, 2)
assert round((189.16 / 225.92 - 1) * 100, 2) == round(drawdown(px.MS).iloc[-1], 2)
# Closes in a row below the highest close so far; the close after such a run is back at the high.
under = px.MS < px.MS.cummax()
in_a_row = under.groupby((~under).cumsum()).cumsum()
top = px.MS.idxmax()                  # every fall before the year's highest close was recovered
p("Morgan Stanley: longest recovered fall, trading days high to back / trading days since the year's highest close", f"{in_a_row[:top].max() + 1} / {len(px.MS[top:]) - 1}")
assert in_a_row[:top].max() + 1 == len(px.MS[high:back]) - 1 and under.iloc[-1]

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
for col, colour, name in [("MS", cs.MAROON, "Morgan Stanley"), ("SPY", cs.BLUE, "the market fund")]:
    curve = drawdown(px[col])
    ax.plot(curve.index, curve, color=colour, lw=2, label=f"drawdown of {name}")
dd_ms, dd_spy = drawdown(px.MS), drawdown(px.SPY)
cs.note(ax, minus(f"Morgan Stanley's maximum drawdown:\n{dd_ms.min():.1f}% on {day(dd_ms.idxmin())} 2026"), (dd_ms.idxmin(), dd_ms.min()), (-14, -4))
cs.note(ax, minus(f"the market's maximum\ndrawdown: {dd_spy.min():.1f}%\non {day(dd_spy.idxmin())} 2026"), (dd_spy.idxmin(), dd_spy.min()), (30, -10))
cs.note(ax, minus(f"last day: {dd_ms.iloc[-1]:.1f}%"), (dd_ms.index[-1], dd_ms.iloc[-1]), (-18, -22))
cs.note(ax, f"high of {day(high)}", (high, dd_ms[high]), (-8, 16))
cs.note(ax, f"back at that high\non {day(back)}", (back, dd_ms[back]), (10, 16))
cs.note(ax, f"high of {day(px.MS.idxmax())}", (px.MS.idxmax(), dd_ms[px.MS.idxmax()]), (10, 16))
# Table 1's worst day, counted from the first close of the year as the chart counts it
worst = dd.idxmin()                  # 21 November, the lowest of the eleven closes' drawdowns
cs.note(ax, minus(f"{day(worst)} 2025: {dd_ms[worst]:.1f}%"), (worst, dd_ms[worst]), (12, -16))
p("chart labels: highs / back / Table 1's worst day", f"{day(high)}, {day(px.MS.idxmax())} / {day(back)} / {day(worst)} {dd_ms[worst]:.1f}%")
p("chart labels: lowest Morgan Stanley / lowest market / last day", f"{dd_ms.min():.1f}% / {dd_spy.min():.1f}% / {dd_ms.iloc[-1]:.1f}%")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_ylim(dd_ms.min() - 3, 6)      # room above zero, so the label at the recovery clears the title
ax.set_xlabel("Trading day")
ax.set_ylabel("Close below the highest close so far (%)")
cs.title(ax, "Drawdown through the year: Morgan Stanley and the market")
ax.legend()
cs.save(fig, OUT / "drawdown.svg")
