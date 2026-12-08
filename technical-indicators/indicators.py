# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Indicators: a price pattern turned into a number".

Part 1 uses made-up round numbers, so every number can be redone by hand: ten closes of WMT (a
4-day simple and exponentially weighted average, 4-day momentum, a band two standard deviations
around the 10-day average), twenty closes of CVX that fall to a low and rise again (how late a
4-day and an 8-day average turn), and three stocks on one day (the same gap on three scales).
Part 2 computes the same indicators on the blog data (SPY, NVDA, GS, XOM, GLD, 2020-2025) and
counts: days outside the bands, days from the 2020 low to the first rise of each average,
crosses of pairs of averages, and correlations between indicators. No trading rule is run and
no profit is computed.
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
HAND_DAY = "2020-03-16"   # the day worked by hand in part 2


def p(label, value):
    print(f"{label:<78} {value}")


def same(shown, exact, digits=2):
    # a sum the post shows, redone from the rounded digits shown, must give the digits shown
    assert round(shown, digits) == round(exact, digits), f"shown digits give {shown}, exact is {exact}"


def first_rise(avg, low):
    """The first day after `low` on which the average is above its value of the day before."""
    change = avg.diff()
    # no change yet on the day of the low, and already rising on the first day there is one:
    # the file cannot show when the average first rose
    if pd.isna(change[low]) and change[change.first_valid_index()] > 0:
        return None
    return change[low:].gt(0).idxmax()


def crosses(s, fast, slow):
    """Days on which the fast average moved from one side of the slow average to the other."""
    side = np.sign(s.rolling(fast).mean() - s.rolling(slow).mean()).dropna()
    return side.index[side.diff().abs() > 0]


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: ten closes of WMT, a window of 4 days ==")
N = 4
wmt = pd.Series([99.0, 99, 102, 102, 99, 100, 101, 104, 104, 90], index=range(1, 11))
sma = wmt.rolling(N).mean()                       # the mean of the last 4 closes
ALPHA = 2 / (N + 1)                               # weight of the newest close
ema = wmt.ewm(span=N, adjust=False).mean()        # starts at the first close, then the recursion
mom = wmt / wmt.shift(N) - 1                      # close over the close 4 days before, minus one
for d in wmt.index:
    p(f"day {d}: close / 4-day simple average / 4-day exponentially weighted average / 4-day momentum",
      f"{wmt[d]:.0f} / {sma[d]:.2f} / {ema[d]:.2f} / {mom[d]:+.2%}".replace("+nan%", "none").replace("nan", "none"))

p("day 10 simple average: (101 + 104 + 104 + 90) / 4", f"{(101 + 104 + 104 + 90) / 4:.2f}")
p("day 10: change of the close / change of the simple average", f"{wmt[10] - wmt[9]:+.0f} / {sma[10] - sma[9]:+.2f}")
p("day 10: (close that enters - close that leaves) / 4 = (90 - 100) / 4", f"{(wmt[10] - wmt[6]) / N:+.2f}")
assert np.allclose(sma.diff().dropna(), ((wmt - wmt.shift(N)) / N).dropna())     # the identity, every day
assert sma[10] == 99.75 and sma[9] == 102.25

p("weight of the newest close: 2 / (4 + 1)", f"{ALPHA:.2f}")
p("day 3 by hand: 0.4 x 102 + 0.6 x 99", f"{0.4 * 102 + 0.6 * 99:.2f}")
p("day 10 by hand: 0.4 x 90 + 0.6 x 102.72", f"{0.4 * 90 + 0.6 * 102.72:.3f}")
p("  its two parts: 0.4 x 90 / 0.6 x 102.72", f"{0.4 * 90:.0f} / {0.6 * 102.72:.3f}")
p("weight of the close of day 9 on day 10: 0.6 x 0.4", f"{0.6 * 0.4:.2f}")
same(0.4 * 90 + 0.6 * round(ema[9], 2), ema[10])
same(0.4 * 102 + 0.6 * 99, ema[3])
p("day 10: change of the simple average / of the exponentially weighted average",
  f"{sma[10] - sma[9]:+.2f} / {ema[10] - ema[9]:+.2f}")
weights = ALPHA * (1 - ALPHA) ** np.arange(4)
p("weights of the closes of days 10, 9, 8, 7 in the exponentially weighted average",
  " / ".join(f"{x:.1%}" for x in weights))
p("  their sum / weight left for all the earlier closes", f"{weights.sum():.1%} / {1 - weights.sum():.1%}")
p("  weight of each of the 4 closes in the simple average", f"{1 / N:.0%}")

# three ways to start the exponentially weighted average
ema_default = wmt.ewm(span=N).mean()              # pandas default, adjust=True
ema_book = sma.copy()                             # starts at the simple average of the first 4 closes
for d in range(N + 1, 11):
    ema_book[d] = ALPHA * wmt[d] + (1 - ALPHA) * ema_book[d - 1]
p("pandas default (adjust=True): weights of the newest close and the two before it, (1 - 0.4) to the power 0, 1, 2",
  " / ".join(f"{(1 - ALPHA) ** k:g}" for k in range(3)))
for d in (4, 10):
    p(f"day {d}: start at the first close / at the 4-day simple average / pandas default (adjust=True)",
      f"{ema[d]:.2f} / {ema_book[d]:.2f} / {ema_default[d]:.2f}")

p("day 10 momentum: 90 / 100 - 1", f"{90 / 100 - 1:+.2%}")
rises = (sma.diff() > 0).loc[5:]
p("days 5 to 10 on which the simple average rose", " ".join(str(d) for d in rises[rises].index))
p("days 5 to 10 on which the momentum was above zero", " ".join(str(d) for d in mom[mom > 0].index))
assert list(rises[rises].index) == list(mom[mom > 0].index)

print("\n== made-up: the same ten closes as one window of 10 days ==")
mean10, dev = wmt.mean(), wmt - wmt.mean()
sd10 = wmt.std()                                  # divides by n - 1
p("average of the ten closes", f"{mean10:.2f}")
p("distance of each close from the average", " ".join(f"{x:+.0f}" for x in dev))
p("sum of the squared distances / divided by 9 / square root", f"{(dev ** 2).sum():.0f} / {(dev ** 2).sum() / 9:.0f} / {sd10:.2f}")
upper, lower = mean10 + 2 * sd10, mean10 - 2 * sd10
p("upper band / lower band", f"{upper:.2f} / {lower:.2f}")
boll = (wmt[10] - mean10) / (2 * sd10)
p("Bollinger position of day 10: (90 - 100) / (2 x 4)", f"{boll:+.2f}")
p("%B of day 10: (90 - 92) / (108 - 92), and (b + 1) / 2", f"{(wmt[10] - lower) / (upper - lower):+.3f}, {(boll + 1) / 2:+.3f}")
gap_pct = wmt[10] / sma[10] - 1
p("day 10: close against the 4-day simple average, in percent", f"{gap_pct:+.2%}")
six = pd.DataFrame({"gap": wmt / sma - 1, "momentum": mom}).dropna()
p(f"days 5 to 10 ({len(six)} days): correlation of the gap in percent with the momentum", f"{six.corr().iloc[0, 1]:.2f}")
assert sd10 == 4 and boll == -1.25

print("\n== made-up: twenty closes of CVX, down $2 a day to a low, then up $2 a day ==")
cvx = pd.Series([110.0 - 2 * d for d in range(11)] + [90.0 + 2 * d for d in range(1, 10)], index=range(1, 21))
SHORT, LONG = 4, 8
c_short, c_long = cvx.rolling(SHORT).mean(), cvx.rolling(LONG).mean()
c_low = cvx.idxmin()
up_short, up_long = first_rise(c_short, c_low), first_rise(c_long, c_low)
c_cross = crosses(cvx, SHORT, LONG)
p("close of day 1 / fall or rise a day", f"{cvx[1]:.0f} / {cvx[1] - cvx[2]:.0f}")
for d in range(10, 17):
    p(f"day {d}: close / 4-day average / 8-day average", f"{cvx[d]:.0f} / {c_short[d]:.1f} / {c_long[d]:.1f}")
p("day of the low / its close", f"{c_low} / {cvx[c_low]:.0f}")
p("4-day average first rises on day / days after the low / close that day", f"{up_short} / {up_short - c_low} / {cvx[up_short]:.0f}")
p("8-day average first rises on day / days after the low / close that day", f"{up_long} / {up_long - c_low} / {cvx[up_long]:.0f}")
p("crosses of the 8-day average by the 4-day average: days", " ".join(str(d) for d in c_cross))
p("  close on the day of the cross / rise from the low", f"{cvx[c_cross[0]]:.0f} / {cvx[c_cross[0]] - cvx[c_low]:+.0f}")
p("day 14: close / close 4 days before", f"{cvx[14]:.0f} / {cvx[10]:.0f}")
p("day 16: close / close 8 days before", f"{cvx[16]:.0f} / {cvx[8]:.0f}")
p("day 12, the first day the close rises: close / close 8 days before", f"{cvx[12]:.0f} / {cvx[4]:.0f}")
assert (up_short, up_long, list(c_cross)) == (14, 16, [15])

print("\n== made-up: three stocks on one day, the same gap on three scales ==")
day = pd.DataFrame({"close": [380.0, 194.0, 9.0], "average": [400.0, 200.0, 10.0], "sd": [20.0, 4.0, 0.25]},
                   index=["TSLA", "JPM", "F"])
day["gap"] = day["close"] - day["average"]
day["gap_pct"] = day["gap"] / day["average"]
day["bollinger"] = day["gap"] / (2 * day["sd"])
for t, row in day.iterrows():
    p(f"{t}: close / 20-day average / standard deviation", f"{row.close:.2f} / {row.average:.2f} / {row.sd:.2f}")
    p(f"{t}: gap in dollars / in percent of the average / Bollinger position",
      f"{row.gap:+.2f} / {row.gap_pct:+.1%} / {row.bollinger:+.2f}")
for col in ("gap", "gap_pct", "bollinger"):
    p(f"rank by {col} (1 = furthest below its average)", " ".join(f"{t} {int(k)}" for t, k in day[col].rank().items()))
assert len({tuple(day[c].rank()) for c in ("gap", "gap_pct", "bollinger")}) == 3     # three different orders

# ------------------------------------------------------- part 2: real data ----
px = md.prices()
T = md.TICKERS
spy = px["SPY"]
W = 20
print()
p("prices: trading days / first day / last day", f"{len(px)} / {px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("days with a 20-day average / with a 20-day momentum", f"{int(spy.rolling(W).mean().notna().sum())} / {int((spy / spy.shift(W)).notna().sum())}")
p("first day with a 20-day average / with a 100-day average", f"{px.index[W - 1]:%d %B %Y} / {px.index[99]:%d %B %Y}")
assert (len(px), int(spy.rolling(W).mean().notna().sum())) == (1467, 1448)

print(f"\n== step 1: SPY on {HAND_DAY}, by hand ==")
win = spy.loc[:HAND_DAY].iloc[-W:]
then = spy.loc[:HAND_DAY].index[-(W + 1)]
before = spy.loc[:HAND_DAY].index[-2]
s_sma, s_sd, close = win.mean(), win.std(), spy[HAND_DAY]
A20 = 2 / (W + 1)
s_ema = spy.ewm(span=W, adjust=False).mean()
p("the 20 closes: first / last", f"{win.iloc[0]:.2f} / {close:.2f}")
p("20-day simple average", f"{s_sma:.2f}")
p("weight of the newest close, 2 / 21", f"{A20:.4f}")
p(f"exponentially weighted average on {before:%d %B} / on {HAND_DAY}", f"{s_ema[before]:.2f} / {s_ema[HAND_DAY]:.2f}")
p("  by hand: 0.0952 x 218.09 + 0.9048 x (the day before)", f"{0.0952 * round(close, 2) + 0.9048 * round(s_ema[before], 2):.2f}")
same(0.0952 * round(close, 2) + 0.9048 * round(s_ema[before], 2), s_ema[HAND_DAY])
p(f"close 20 trading days earlier, on {then:%d %B %Y}", f"{spy[then]:.2f}")
p("20-day momentum: 218.09 / 306.97 - 1", f"{close / spy[then] - 1:+.2%}")
same(100 * (218.09 / 306.97 - 1), 100 * (close / spy[then] - 1))
p("standard deviation of the 20 closes", f"{s_sd:.2f}")
p("upper band / lower band (computed before rounding)", f"{s_sma + 2 * s_sd:.2f} / {s_sma - 2 * s_sd:.2f}")
p("close minus average", f"{close - s_sma:+.2f}")
p("Bollinger position: -54.79 / (2 x 25.62)", f"{(close - s_sma) / (2 * s_sd):+.2f}")
same(-54.79 / (2 * 25.62), (close - s_sma) / (2 * s_sd))
same(218.09 - 272.88, close - s_sma)
p("the same day with other starts: pandas default (adjust=True)", f"{spy.ewm(span=W).mean()[HAND_DAY]:.2f}")
after5, after20 = spy.index[spy.index.get_loc(HAND_DAY) + 5], spy.index[spy.index.get_loc(HAND_DAY) + W]
p(f"close 5 trading days later, on {after5:%d %B} / change", f"{spy[after5]:.2f} / {spy[after5] / close - 1:+.1%}")
p(f"close 20 trading days later, on {after20:%d %B} / change", f"{spy[after20]:.2f} / {spy[after20] / close - 1:+.1%}")
assert f"{s_sma:.2f} {s_sd:.2f} {s_sma + 2 * s_sd:.2f} {s_sma - 2 * s_sd:.2f}" == "272.88 25.62 324.13 221.63"
assert f"{(close - s_sma) / (2 * s_sd):+.2f} {close / spy[then] - 1:+.2%}" == "-1.07 -28.95%"

print(f"\n== step 2: the five tickers on {HAND_DAY}, three scales; days outside the bands ==")
ind = {}
for t in T:
    s = px[t]
    avg, sd = s.rolling(W).mean(), s.rolling(W).std()
    ind[t] = pd.DataFrame({"gap": s / avg - 1, "bollinger": (s - avg) / (2 * sd), "momentum": s / s.shift(W) - 1})
    d = s[HAND_DAY] - avg[HAND_DAY]
    b = ind[t]["bollinger"].dropna()
    p(f"{t}: close / 20-day average / gap in dollars / in percent / Bollinger position",
      f"{s[HAND_DAY]:.2f} / {avg[HAND_DAY]:.2f} / {d:+.2f} / {d / avg[HAND_DAY]:+.2%} / {b[HAND_DAY]:+.2f}")
    p(f"{t}: days below the lower band / above the upper band / inside, of {len(b)}",
      f"{(b < -1).sum()} / {(b > 1).sum()} / {((b >= -1) & (b <= 1)).sum()} ({((b >= -1) & (b <= 1)).mean():.1%} inside)")
    shown = round(s[HAND_DAY], 2) / round(avg[HAND_DAY], 2) - 1
    p(f"{t}:   gap in percent redone from the two-decimal close and average / computed before rounding",
      f"{shown:+.2%} / {d / avg[HAND_DAY]:+.2%}" + ("" if f"{shown:+.2%}" == f"{d / avg[HAND_DAY]:+.2%}" else "  (last digit differs)"))
p("order by gap in dollars, furthest below first", " ".join(pd.Series({t: px[t][HAND_DAY] - px[t].rolling(W).mean()[HAND_DAY] for t in T}).sort_values().index))
p("order by gap in percent", " ".join(pd.Series({t: ind[t]["gap"][HAND_DAY] for t in T}).sort_values().index))
p("order by Bollinger position", " ".join(pd.Series({t: ind[t]["bollinger"][HAND_DAY] for t in T}).sort_values().index))

print("\n== step 3: trading days from each ticker's 2020 low to the first rise of three averages ==")
loc = px.index.get_loc
lag = {}
for t in T:
    s = px[t]
    low = s["2020"].idxmin()
    ups = {"sma20": first_rise(s.rolling(W).mean(), low), "ema20": first_rise(s.ewm(span=W, adjust=False).mean(), low),
           "sma100": first_rise(s.rolling(100).mean(), low)}
    lag[t] = (low, ups)
    p(f"{t}: low on {low:%d %B} at {s[low]:.2f}; 20-day simple / 20-day exponentially weighted / 100-day simple",
      " / ".join("not measurable" if u is None else f"{loc(u) - loc(low)} ({u:%d %B})" for u in ups.values()))
# the file starts in January 2020, so a 100-day average has no change before this day:
# between a low in March and this day the file cannot show whether it rose
first100 = px.index[100]
p("first day with a change of the 100-day average", f"{first100:%d %B %Y}")
for t in T:
    low, ups = lag[t]
    change = px[t].rolling(100).mean().diff()
    if ups["sma100"] is None:
        p(f"{t}: change of the 100-day average on {first100:%d %B} (already rising)", f"{change[first100]:+.4f}")
    else:
        before = px.index[loc(ups["sma100"]) - 1]
        assert (change[first100:before] < 0).all()            # it fell on every day the file can measure
        p(f"{t}: 100-day average fell on every day from {first100:%d %B} to {before:%d %B}, trading days after the low",
          f"{loc(first100) - loc(low)} to {loc(before) - loc(low)}")
assert {t: None if u["sma100"] is None else loc(u["sma100"]) - loc(low) for t, (low, u) in lag.items()} == \
    {"SPY": 80, "NVDA": None, "GS": 83, "XOM": 90, "GLD": None}
low, ups = lag["SPY"]
p("SPY: close on the day the 20-day average first rose / close 20 trading days before",
  f"{spy[ups['sma20']]:.2f} / {spy.iloc[loc(ups['sma20']) - W]:.2f}")
p("SPY: close on the day the 100-day average first rose / rise from the low", f"{spy[ups['sma100']]:.2f} / {spy[ups['sma100']] / spy[low] - 1:+.1%}")
assert (f"{low:%Y-%m-%d}", loc(ups["sma20"]) - loc(low), loc(ups["sma100"]) - loc(low)) == ("2020-03-23", 12, 80)

print("\n== step 4: crosses of four pairs of simple averages, January 2020 to October 2025 ==")
PAIRS = ((5, 20), (10, 50), (20, 100), (50, 200))
for t in T:
    counts = [len(crosses(px[t], f, s)) for f, s in PAIRS]
    # the frictions post counts position changes: the rule starts in cash, so a first purchase counts too
    held = [(px[t].rolling(f).mean() > px[t].rolling(s).mean()).astype(float).shift(1).fillna(0).diff().abs().sum() for f, s in PAIRS]
    p(f"{t}: crosses of 5/20, 10/50, 20/100, 50/200", " / ".join(str(c) for c in counts))
    p(f"{t}:   position changes of a rule that starts in cash, same pairs", " / ".join(f"{int(h)}" for h in held))
    above = px[t].rolling(5).mean().iloc[W - 1] > px[t].rolling(W).mean().iloc[W - 1]
    p(f"{t}:   5-day average above the 20-day one on the first day both exist (a first purchase)", "yes" if above else "no")
    assert int(held[0]) == counts[0] + int(above)
assert [len(crosses(spy, f, s)) for f, s in PAIRS] == [71, 31, 11, 4]
years = len(px) / md.TRADING_DAYS
p("years in the file (trading days / 252)", f"{years:.2f}")
p("SPY: crosses a year, 5/20 and 50/200", f"{71 / years:.1f} / {4 / years:.1f}")

print("\n== step 5: correlations between indicators ==")
for t in T:
    c = ind[t].dropna().corr()
    s = px[t]
    far = pd.DataFrame({"gap20": ind[t]["gap"], "gap200": s / s.rolling(200).mean() - 1}).dropna()
    p(f"{t}: gap and Bollinger / gap and momentum / Bollinger and momentum, {len(ind[t].dropna())} days",
      f"{c.loc['gap', 'bollinger']:.2f} / {c.loc['gap', 'momentum']:.2f} / {c.loc['bollinger', 'momentum']:.2f}")
    p(f"{t}:   gap to the 20-day average and gap to the 200-day average, {len(far)} days", f"{far.corr().iloc[0, 1]:.2f}")
spy_ind = ind["SPY"].dropna()
spy_corr = spy_ind.corr()
p("SPY on the hand day: gap in percent / Bollinger position / momentum",
  f"{spy_ind.loc[HAND_DAY, 'gap']:+.2%} / {spy_ind.loc[HAND_DAY, 'bollinger']:+.2f} / {spy_ind.loc[HAND_DAY, 'momentum']:+.2%}")
assert [f"{spy_corr.loc[a, b]:.2f}" for a, b in (("gap", "bollinger"), ("gap", "momentum"), ("bollinger", "momentum"))] == ["0.83", "0.85", "0.67"]

# ------------------------------------------------------------------ charts ----
cs.apply()

# 1. made-up: ten closes of WMT and two 4-day averages
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Ten made-up closes of WMT and two 4-day averages")
ax.plot(wmt.index, wmt, color=cs.GREY, marker="o", label="close")
ax.plot(sma.index, sma, color=cs.BLUE, marker="o", label="4-day simple moving average")
ax.plot(ema.index, ema, color=cs.MAROON, marker="o", label="4-day exponentially weighted average")
ax.set_xticks(list(wmt.index))
ax.set_xlabel("Day")
ax.set_ylabel("Price (dollars)")
ax.set_ylim(88, 107)
ax.set_xlim(0.5, 13.4)                             # room on the right for the three labels of day 10
cs.note(ax, f"simple moving\naverage {sma[10]:.2f}", (10, sma[10]), (16, 12), dot=False)
cs.note(ax, f"exponentially weighted\naverage {ema[10]:.2f}", (10, ema[10]), (16, -4), dot=False)
cs.note(ax, f"close {wmt[10]:.0f}", (10, wmt[10]), (16, 0), dot=False)
ax.legend()
cs.save(fig, OUT / "made-up.svg")

# 2. made-up: a fall and a rise, and the day each average first rises
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Twenty made-up closes of CVX: the day each average first rises")
ax.plot(cvx.index, cvx, color=cs.GREY, marker="o", label="close")
ax.plot(c_short.index, c_short, color=cs.MAROON, marker="o", label="4-day average")
ax.plot(c_long.index, c_long, color=cs.BLUE, marker="o", label="8-day average")
ax.set_xticks(list(cvx.index))
ax.set_xlabel("Day")
ax.set_ylabel("Price (dollars)")
ax.set_ylim(84, 112)
cs.note(ax, f"day {c_low}: the low, {cvx[c_low]:.0f}", (c_low, cvx[c_low]), (0, -24), dot=False)
cs.note(ax, f"day {up_short}: the 4-day\naverage first rises", (up_short, c_short[up_short]), (36, -30), dot=False)
cs.note(ax, f"day {up_long}: the 8-day\naverage first rises", (up_long, c_long[up_long]), (44, -22), dot=False)
ax.legend()
cs.save(fig, OUT / "made-up-lag.svg")

# 3. SPY: the band around the 20-day average, February to July 2020
hand = pd.Timestamp(HAND_DAY)
avg20, sd20 = spy.rolling(W).mean(), spy.rolling(W).std()
up_band, low_band = avg20 + 2 * sd20, avg20 - 2 * sd20
view = slice("2020-01-30", "2020-07-31")
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "SPY's close, its 20-day average and the two bands, February to July 2020")
ax.fill_between(up_band[view].index, low_band[view], up_band[view], color=cs.BLUE, alpha=0.12, lw=0)
ax.plot(up_band[view].index, up_band[view], color=cs.BLUE, lw=0.8, label="upper band: the average plus two standard deviations")
ax.plot(avg20[view].index, avg20[view], color=cs.BLUE, label="20-day average")
ax.plot(low_band[view].index, low_band[view], color=cs.BLUE, lw=0.8, ls="--", label="lower band: the average minus two standard deviations")
ax.plot(spy[view].index, spy[view], color=cs.MAROON, label="SPY close")
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Price (dollars)")
ax.set_ylim(190, 350)
cs.note(ax, f"16 March: close {spy[hand]:.2f},\nlower band {low_band[hand]:.2f}", (hand, spy[hand]), (-24, -12))
ax.legend()
cs.save(fig, OUT / "bands.svg")

# 4. SPY: the 2020 low and the day each average first rose
view = slice("2020-01-01", "2020-07-31")
avg100 = spy.rolling(100).mean()
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "SPY after the 2020 low: the day each average stopped falling")
ax.plot(spy[view].index, spy[view], color=cs.MAROON, label="SPY close")
ax.plot(avg20[view].index, avg20[view], color=cs.BLUE, label="20-day average")
ax.plot(avg100[view].index, avg100[view], color=cs.GREY, label="100-day average")
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Price (dollars)")
ax.set_ylim(190, 350)
d20, d100 = ups["sma20"], ups["sma100"]
cs.note(ax, f"{low.day} March: the low, {spy[low]:.2f}", (low, spy[low]), (-30, -8))
cs.note(ax, f"{d20.day} April: the 20-day average\nfirst rises, {loc(d20) - loc(low)} trading days later", (d20, avg20[d20]), (40, -34))
cs.note(ax, f"{d100.day} July: the 100-day average\nrises, {loc(d100) - loc(low)} trading days later", (d100, avg100[d100]), (-40, -40))
ax.legend()
cs.save(fig, OUT / "lag.svg")

# 5. SPY: two indicators with the same 20-day window, one dot per trading day
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, f"SPY: two indicators with the same 20-day window, correlation {spy_corr.loc['gap', 'momentum']:.2f}")
ax.scatter(100 * spy_ind["gap"], 100 * spy_ind["momentum"], s=6, color=cs.GREY, rasterized=True, label="one trading day")
ax.axhline(0, color=cs.INK, lw=0.6)
ax.axvline(0, color=cs.INK, lw=0.6)
ax.set_xlabel("Gap in percent: the close against its 20-day average (%)")
ax.set_ylabel("20-day momentum (% change over 20 days)")
cs.note(ax, "16 March 2020", (100 * spy_ind.loc[HAND_DAY, "gap"], 100 * spy_ind.loc[HAND_DAY, "momentum"]), (40, -6))
cs.save(fig, OUT / "agreement.svg")
