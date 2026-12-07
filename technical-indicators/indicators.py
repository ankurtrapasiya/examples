# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Indicators: a price pattern turned into a number".

Three rolling statistics of SPY's price (a 20-day and a 100-day simple moving average, the
20-day Bollinger position, the 20-day momentum), what the lookback does to lag and to how often a
crossover flips, one Bollinger value worked by hand, and how much three indicators built from the
same 20 days of prices agree with each other. Concept only: no trading rule is run here.
Every number the post states is checked here, so the script stops if the data moves.
Run:  uv run examples/technical-indicators/indicators.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("technical-indicators")
HAND_DAY = "2020-03-16"   # the day worked by hand in the post
TICKERS = ["SPY", "NVDA", "GS", "XOM", "GLD"]


def p(label, value):
    print(f"{label:<66} {value}")


def check(shown, stated):
    # stop if a number the post states no longer matches the data
    assert str(shown) == str(stated), f"the post says {stated}, the data gives {shown}"


all_px = md.prices(TICKERS)
px = all_px["SPY"]
sma20, sma100 = px.rolling(20).mean(), px.rolling(100).mean()
sd20 = px.rolling(20).std()
boll = (px - sma20) / (2 * sd20)            # how many two-standard-deviation bands the price is from its average
mom20 = px / px.shift(20) - 1               # 20-day momentum: the return over the last 20 days
pct = lambda x: f"{100 * x:+.2f}%"  # noqa: E731

# --- one Bollinger value by hand ------------------------------------------------------------
w = px.loc[:HAND_DAY].iloc[-20:]
gap = w.iloc[-1] - w.mean()
print(f"Bollinger position on {HAND_DAY}, by hand")
p("  last 20 closes, first and last", f"{w.iloc[0]:.2f} ... {w.iloc[-1]:.2f}")
p("  20-day average of the close", f"{w.mean():.2f}")
p("  20-day standard deviation of the close", f"{w.std():.2f}")
p("  close minus average", f"{gap:+.2f}")
p("  divided by two standard deviations", f"{gap / (2 * w.std()):+.2f}")
p("  20-day momentum the same day", pct(mom20[HAND_DAY]))
p("  price over the 20-day average, minus one", pct(px[HAND_DAY] / sma20[HAND_DAY] - 1))
check(f"{w.iloc[0]:.2f}", "306.18")
check(f"{w.iloc[-1]:.2f}", "218.09")
check(f"{w.mean():.2f}", "272.88")
check(f"{w.std():.2f}", "25.62")
check(f"{gap:+.2f}", "-54.79")
check(f"{gap / (2 * w.std()):+.2f}", "-1.07")
check(pct(mom20[HAND_DAY]), "-28.95%")
check(pct(px[HAND_DAY] / sma20[HAND_DAY] - 1), "-20.08%")

# --- the rows the post shows ----------------------------------------------------------------
print()
print(f"Five trading days ending {HAND_DAY}: close and 20-day average")
rows = pd.DataFrame({"close": px, "average_20d": sma20}).loc[:HAND_DAY].iloc[-5:]
print(rows.round(2).to_string())
check(list(rows["close"].round(2)), "[262.25, 249.46, 225.6, 244.88, 218.09]")
check(list(rows["average_20d"].round(2)), "[287.23, 284.46, 280.4, 277.32, 272.88]")

then = px.loc[:HAND_DAY].index[-21]         # 20 trading days before the hand day
print()
p(f"close on {HAND_DAY}", f"{px[HAND_DAY]:.2f}")
p(f"close 20 trading days earlier, on {then.date()}", f"{px[then]:.2f}")
p("20-day momentum", f"{px[HAND_DAY]:.2f} / {px[then]:.2f} - 1 = {pct(px[HAND_DAY] / px[then] - 1)}")
check(f"{then.date()} {px[then]:.2f}", "2020-02-14 306.97")

upper, lower = sma20 + 2 * sd20, sma20 - 2 * sd20
print()
p(f"upper band on {HAND_DAY} (average plus two standard deviations)", f"{upper[HAND_DAY]:.2f}")
p(f"lower band on {HAND_DAY} (average minus two standard deviations)", f"{lower[HAND_DAY]:.2f}")
check(f"{upper[HAND_DAY]:.2f} {lower[HAND_DAY]:.2f}", "324.13 221.63")

# --- one scale: the same gap in dollars, in percent and in bands, for two tickers ------------
cheap = all_px.loc[HAND_DAY].drop("SPY").idxmin()   # the ticker with the lowest close that day
print()
print(f"Gap between close and 20-day average on {HAND_DAY}")
for name in ("SPY", cheap):
    s = all_px[name]
    avg, sd = s.rolling(20).mean()[HAND_DAY], s.rolling(20).std()[HAND_DAY]
    d = s[HAND_DAY] - avg
    p(f"  {name}: close, average", f"{s[HAND_DAY]:.2f}, {avg:.2f}")
    p(f"  {name}: gap in dollars, in percent, in bands", f"{d:+.2f}, {pct(d / avg)}, {d / (2 * sd):+.2f}")
    if name != "SPY":
        check(f"{name} {s[HAND_DAY]:.2f} {avg:.2f} {d:+.2f} {pct(d / avg)} {d / (2 * sd):+.2f}", "NVDA 4.88 6.60 -1.72 -26.04% -1.21")

# --- lag: how long after the 2020 low each average turned up --------------------------------
low = px["2020"].idxmin()
up20 = sma20[low:].diff().gt(0).idxmax()
up100 = sma100[low:].diff().gt(0).idxmax()
# trading days between two dates: rows of the price index, so market holidays are not counted
bd = lambda a, b: int(px.index.get_loc(b) - px.index.get_loc(a))  # noqa: E731
print()
p("2020 price low", low.date())
p("20-day average first rose on", f"{up20.date()}  ({bd(low, up20)} trading days later)")
p("100-day average first rose on", f"{up100.date()}  ({bd(low, up100)} trading days later)")
p("first 20-day value exists on", px.index[19].date())
p("first 100-day value exists on", px.index[99].date())
check(f"{px.index[19].date()} {px.index[99].date()}", "2020-01-30 2020-05-26")
check(f"{len(px)} {px.index[0].date()} {px.index[-1].date()}", "1467 2020-01-02 2025-10-31")
check(low.date(), "2020-03-23")
check(f"{up20.date()} {bd(low, up20)}", "2020-04-08 12")
check(f"{up100.date()} {bd(low, up100)}", "2020-07-16 80")

# --- noise: how often a fast average crosses the 100-day average ------------------------------
print()
print("Crossings, 2020 to 2025 (a fast average crosses the 100-day average)")
crossings = {}
for fast in (5, 10, 20, 50):
    side = np.sign(px.rolling(fast).mean() - sma100).dropna()
    crossings[fast] = side.index[side.diff().abs() > 0]
    p(f"  fast window {fast:>3} days", f"{len(crossings[fast])} crossings")
check([len(crossings[f]) for f in (5, 10, 20, 50)], "[20, 17, 11, 9]")
for fast in (5, 50):
    print(f"  {fast}-day crossing dates:", ", ".join(str(d.date()) for d in crossings[fast]))

# --- redundancy: three indicators from the same 20 days -------------------------------------
ind = pd.DataFrame({"sma_ratio": px / sma20 - 1, "bollinger": boll, "momentum_20d": mom20}).dropna()
corr = ind.corr()
print()
print("Correlation between the three 20-day indicators, 2020 to 2025")
print(corr.round(2).to_string())
check(f"{corr.loc['sma_ratio', 'bollinger']:.2f}", "0.83")
check(f"{corr.loc['sma_ratio', 'momentum_20d']:.2f}", "0.85")
check(f"{corr.loc['bollinger', 'momentum_20d']:.2f}", "0.67")

# --- charts ---------------------------------------------------------------------------------
cs.apply()
day = lambda d: f"{d.day} {d:%B}"  # noqa: E731
hand = pd.Timestamp(HAND_DAY)

# 1. the price and two averages of it, whole sample
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(px.index, px, color=cs.MAROON, lw=1.0, label="SPY close")
ax.plot(sma20.index, sma20, color=cs.BLUE, label="20-day average")
ax.plot(sma100.index, sma100, color=cs.GREY, label="100-day average")
ax.set_xlabel("Date")
ax.set_ylabel("Price (dollars)")
cs.title(ax, "SPY's closing price and two averages of it, 2020 to 2025")
ax.legend()
cs.save(fig, OUT / "averages.svg")

# 2. the band around the average, and the position inside it
win = slice("2020-01-30", "2020-07-31")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
ax1.fill_between(upper[win].index, lower[win], upper[win], color=cs.BLUE, alpha=0.12, lw=0)
ax1.plot(upper[win].index, upper[win], color=cs.BLUE, lw=0.8, label="upper band (average plus two standard deviations)")
ax1.plot(sma20[win].index, sma20[win], color=cs.BLUE, label="20-day average")
ax1.plot(lower[win].index, lower[win], color=cs.BLUE, lw=0.8, ls="--", label="lower band (average minus two standard deviations)")
ax1.plot(px[win].index, px[win], color=cs.MAROON, label="SPY close")
ax1.scatter([hand], [px[hand]], s=70, facecolors="none", edgecolors=cs.MAROON, linewidths=1.6, zorder=5, label=f"{day(hand)} 2020")
ax1.set_xlabel("Date (2020)")
ax1.set_ylabel("Price (dollars)")
cs.title(ax1, "The close, its 20-day average and the band around it", 1)
ax1.legend()

ax2.plot(boll[win].index, boll[win], color=cs.MAROON, label="Bollinger position")
ax2.scatter([hand], [boll[hand]], s=70, facecolors="none", edgecolors=cs.MAROON, linewidths=1.6, zorder=5, label=f"{day(hand)} 2020")
days = boll[win].index                      # one point per day, so the legend placer sees the lines
for level, style, name in ((1, "-", "+1: on the upper band"), (0, "-", "0: on the 20-day average"), (-1, "--", "-1: on the lower band")):
    ax2.plot(days, [level] * len(days), color=cs.BLUE, lw=0.8 if level else 1.6, ls=style, label=name)
ax2.set_yticks([-2, -1, 0, 1, 2])
ax2.set_xlabel("Date (2020)")
ax2.set_ylabel("Bollinger position (bands from the average)")
cs.title(ax2, "The same days as a position: where the close sits in the band", 2)
ax2.legend()
cs.save(fig, OUT / "bands.svg")

# 3. lag: the low, then the day each average first rose
win = slice("2020-01-01", "2020-07-31")
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(px[win].index, px[win], color=cs.MAROON, label="SPY close")
ax.plot(sma20[win].index, sma20[win], color=cs.BLUE, label="20-day average")
ax.plot(sma100[win].index, sma100[win], color=cs.GREY, label="100-day average")
floor, top = px[win].min() * 0.97, px[win].max() * 1.02
marks = ((low, cs.MAROON, f"price low, {day(low)}"),
         (up20, cs.BLUE, f"20-day average first rises, {day(up20)} ({bd(low, up20)} trading days later)"),
         (up100, cs.GREY, f"100-day average first rises, {day(up100)} ({bd(low, up100)} trading days later)"))
for d, c, text in marks:
    ax.plot([d, d], [floor, top], color=c, lw=1.0, ls="--", label=text)
ax.set_ylim(floor, top)
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Price (dollars)")
cs.title(ax, "After the low, the short average turns first and the long one much later")
ax.legend()
cs.save(fig, OUT / "lag.svg")

# 4. noise: every crossing of the 100-day average, for a fast and a slow average
fig, axes = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
for n, (ax, fast) in enumerate(zip(axes, (5, 50)), start=1):
    line = px.rolling(fast).mean()
    days = crossings[fast]
    ax.plot(sma100.index, sma100, color=cs.GREY, label="100-day average")
    ax.plot(line.index, line, color=cs.BLUE, lw=1.0, label=f"{fast}-day average")
    ax.scatter(days, sma100[days], s=28, color=cs.MAROON, zorder=5, label="a crossing")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (dollars)")
    cs.title(ax, f"The {fast}-day average crossed the 100-day average {len(days)} times", n)
    ax.legend()
cs.save(fig, OUT / "crossings.svg")

# 5. agreement: two indicators built from the same 20 days, one dot per day
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.scatter(100 * ind["sma_ratio"], 100 * ind["momentum_20d"], s=6, color=cs.GREY, rasterized=True, label="one trading day")
ax.axhline(0, color=cs.INK, lw=0.6)
ax.axvline(0, color=cs.INK, lw=0.6)
ax.set_xlabel("Close against its 20-day average (% above or below)")
ax.set_ylabel("20-day momentum (% change over 20 days)")
cs.title(ax, f"Two indicators from the same 20 days: correlation {corr.loc['sma_ratio', 'momentum_20d']:.2f}")
cs.save(fig, OUT / "agreement.svg")
