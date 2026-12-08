# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Time series: returns are the data, prices are not".

Part 1 uses made-up closes and returns for three well-known names, so every number can be redone
by hand: a dollar change against a return, lag, autocorrelation, the luck band, two periods with
different volatility, and a trailing against a centred window.
Part 2 measures the same things on the blog's five tickers, 2020-2025: autocorrelation of prices,
returns and sizes of returns, a shuffle test, volatility clustering, and a trailing against a
centred moving average.  Run:  uv run examples/time-series-returns-not-prices/time_series.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("time-series-returns-not-prices")
LAGS = range(1, 21)
Z95 = 1.96          # 95% of a normal variable lies within 1.96 standard deviations of its mean


def p(label, value):
    print(f"{label:<64} {value}")


def check(got, want):
    """Fail the run if a number the post states has moved. `want` is the text as the post prints it."""
    assert got == want, f"the post says {want}, the data gives {got}"


def luck_band(n_days):
    """How far from zero the autocorrelation of n independent returns goes in 95% of samples."""
    return Z95 / np.sqrt(n_days)


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: the same $2 rise on three prices ==")
for name, before in [("NFLX", 1000.0), ("DIS", 100.0), ("F", 20.0)]:
    after = before + 2
    p(f"{name}: close before / after / change in dollars / return", f"{before:.0f} / {after:.0f} / {after - before:+.0f} / {after / before - 1:+.1%}")
    p(f"{name}: gain on $1,000 held", f"${1000 * (after / before - 1):.0f}")

print("\n== made-up: eight days of DIS (returns in percent) ==")
dis_r = pd.Series([2.0, -1.0, 3.0, 1.0, -1.0, 2.0, 2.0], index=range(2, 9))
dis = pd.Series(100 * np.cumprod(np.r_[1, 1 + dis_r.values / 100]), index=range(1, 9))
lag1 = dis_r.shift(1)
for d in dis.index:
    ret = f"{dis_r[d]:+.0f}" if d in dis_r.index else "none"
    before = f"{lag1[d]:+.0f}" if d in lag1.index and pd.notna(lag1[d]) else "none"
    p(f"day {d}: close / return / return the day before", f"{dis[d]:.2f} / {ret} / {before}")
p("return of day 3 from the closes shown", f"{round(dis[3], 2)} / {round(dis[2], 2)} - 1 = {round(dis[3], 2) / round(dis[2], 2) - 1:+.2%}")
p("days 1 to 8: closes multiplied / returns added", f"{dis[8] / dis[1] - 1:+.2%} / {dis_r.sum():+.0f}%")
pairs = pd.DataFrame({"today": dis_r, "before": lag1}).dropna()
dev = pairs - pairs.mean()
p("averages: return that day / return the day before", f"{pairs.today.mean():.2f} / {pairs.before.mean():.2f}")
for d, row in dev.iterrows():
    p(f"day {d}: that day minus average / day before minus average / product", f"{row.today:+.0f} / {row.before:+.0f} / {row.today * row.before + 0:+.0f}")
top, sq_t, sq_b = (dev.today * dev.before).sum(), (dev.today ** 2).sum(), (dev.before ** 2).sum()
p("sum of products / sums of squares", f"{top:.0f} / {sq_t:.0f} / {sq_b:.0f}")
p("autocorrelation at lag 1: returns, by hand / by pandas", f"{top / np.sqrt(sq_t * sq_b):+.2f} / {dis_r.autocorr(1):+.2f}")
p("autocorrelation at lag 1: closes", f"{dis.autocorr(1):+.2f}")
p("largest daily return size / lowest and highest close", f"{dis_r.abs().max():.0f}% / {dis.min():.2f} and {dis.max():.2f}")
check((f"{top / np.sqrt(sq_t * sq_b):.2f}", f"{dis_r.autocorr(1):.2f}", f"{dis.autocorr(1):.2f}"), ("-0.50", "-0.50", "0.76"))

print("\n== made-up sample sizes: the luck band, 1.96 / sqrt(days) ==")
for n_days in [100, 400, 1600]:
    p(f"{n_days} days", f"{luck_band(n_days):.3f}")

print("\n== made-up: twelve days of NFLX (returns in percent) ==")
nflx = pd.Series([1.0, 1, -1, -1, -1, 1, -4, 5, 3, 4, -5, -3], index=range(1, 13))
size = nflx.abs()
trail3, centre3 = size.rolling(3).mean(), size.rolling(3, center=True).mean()
for d in nflx.index:
    p(f"day {d}: return / size / trailing 3-day average size / centred", f"{nflx[d]:+.0f} / {size[d]:.0f} / {trail3[d]:.2f} / {centre3[d]:.2f}")
calm, wild = nflx.iloc[:6], nflx.iloc[6:]
for label, x in [("days 1 to 6", calm), ("days 7 to 12", wild), ("all 12 days", nflx)]:
    p(f"{label}: average return / sum of squares / volatility", f"{x.mean():.2f} / {(x ** 2).sum():.0f} / {x.std():.2f}")
p("autocorrelation at lag 1: returns / sizes", f"{nflx.autocorr(1):+.2f} / {size.autocorr(1):+.2f}")
p("largest size on days 1 to 6", f"{size.iloc[:6].max():.0f}")
check((f"{calm.std():.2f}", f"{wild.std():.2f}", f"{nflx.std():.2f}"), ("1.10", "4.47", "3.10"))
check((f"{nflx.autocorr(1):.2f}", f"{size.autocorr(1):.2f}"), ("-0.01", "0.67"))
check((f"{trail3[6]:.2f}", f"{trail3[7]:.2f}", f"{centre3[6]:.2f}"), ("1.00", "2.00", "2.00"))

# ------------------------------------------------------- part 2: real data ----
all_px = md.prices()
all_r = md.daily_returns(all_px)
print("\n== five tickers: dollars against returns ==")
for t in all_px:
    p(f"{t}: first close / last close / median daily change in dollars / median return size",
      f"{all_px[t].iloc[0]:.2f} / {all_px[t].iloc[-1]:.2f} / {all_px[t].diff().abs().median():.2f} / {all_r[t].abs().median():.2%}")
p("NVDA over SPY: median dollar change / median return size",
  f"{all_px['NVDA'].diff().abs().median() / all_px['SPY'].diff().abs().median():.2f} / {all_r['NVDA'].abs().median() / all_r['SPY'].abs().median():.2f}")
nv, nv_step = all_px["NVDA"], all_px["NVDA"].diff().abs().median()
p("NVDA: its median dollar change as a share of its first / last close", f"{round(nv_step, 2) / round(nv.iloc[0], 2):.1%} / {round(nv_step, 2) / round(nv.iloc[-1], 2):.2%}")
p("SPY: lowest / highest close", f"{all_px['SPY'].min():.2f} ({all_px['SPY'].idxmin():%-d %B %Y}) / {all_px['SPY'].max():.2f} ({all_px['SPY'].idxmax():%-d %B %Y})")
p("trading days with a close / daily returns", f"{len(all_px)} / {len(all_r)}")
p("first / last day of prices", f"{all_px.index[0]:%-d %B %Y} / {all_px.index[-1]:%-d %B %Y}")

print("\n== five tickers: autocorrelation at lag 1 ==")
not2020 = all_r.index.year != 2020
n_all, n_2020, n_rest = len(all_r), int((~not2020).sum()), int(not2020.sum())
p("returns: all years / 2020 / 2021 on", f"{n_all} / {n_2020} / {n_rest}")
p("luck band: all years / 2020 / 2021 on", f"{luck_band(n_all):.3f} / {luck_band(n_2020):.3f} / {luck_band(n_rest):.3f}")
for t in all_px:
    x = all_r[t]
    p(f"{t}: close / return / return 2020 / return 2021 on", f"{all_px[t].autocorr(1):.3f} / {x.autocorr(1):+.3f} / {x[~not2020].autocorr(1):+.3f} / {x[not2020].autocorr(1):+.3f}")
    p(f"{t}: size of return, all years / 2021 on", f"{x.abs().autocorr(1):+.3f} / {x[not2020].abs().autocorr(1):+.3f}")
both = [t for t in all_px if abs(all_r[t][~not2020].autocorr(1)) > luck_band(n_2020) and abs(all_r[t][not2020].autocorr(1)) > luck_band(n_rest)
        and all_r[t][~not2020].autocorr(1) * all_r[t][not2020].autocorr(1) > 0]
p("tickers outside the band with the same sign in both periods", len(both))
sizes_out = sum(all_r[t].abs().autocorr(1) > luck_band(n_all) for t in all_px) + sum(all_r[t][not2020].abs().autocorr(1) > luck_band(n_rest) for t in all_px)
p("size autocorrelations above their band, of 10", sizes_out)
check((len(both), int(sizes_out)), (0, 10))

px = all_px["SPY"]
r = all_r["SPY"]
n = len(r)

print("\n== autocorrelation at lag 1 (SPY) ==")
ac_price = [px.autocorr(k) for k in LAGS]
ac_ret = [r.autocorr(k) for k in LAGS]
ac_abs = [r.abs().autocorr(k) for k in LAGS]
p("daily returns in the sample", n)
p("price, lag 1 / lag 20", f"{ac_price[0]:.3f} / {ac_price[-1]:.3f}")
p("return, lag 1 / lag 2 / lag 5", f"{ac_ret[0]:+.3f} / {ac_ret[1]:+.3f} / {ac_ret[4]:+.3f}")
p("absolute return, lag 1 / lag 5 / lag 20", f"{ac_abs[0]:+.3f} / {ac_abs[4]:+.3f} / {ac_abs[-1]:+.3f}")
no2020 = r[r.index.year != 2020]
p("return, lag 1: 2020 alone / all years except 2020", f"{r['2020'].autocorr(1):+.3f} / {no2020.autocorr(1):+.3f}")
p("absolute return, lag 1, all years except 2020", f"{no2020.abs().autocorr(1):+.3f}")
check((len(px), n), (1467, 1466))
check((f"{px.iloc[0]:.2f}", f"{px.iloc[-1]:.2f}"), ("295.39", "674.78"))
check((f"{px.min():.2f}", f"{px.idxmin():%Y-%m-%d}"), ("203.91", "2020-03-23"))
check(f"{px.max():.0f}", "680")
check((f"{ac_price[0]:.3f}", f"{ac_price[-1]:.3f}"), ("0.999", "0.981"))
check((f"{ac_ret[0]:.3f}", f"{r['2020'].autocorr(1):.3f}", f"{no2020.autocorr(1):.3f}"), ("-0.158", "-0.318", "-0.034"))
check((f"{ac_abs[0]:.3f}", f"{ac_abs[-1]:.3f}", f"{no2020.abs().autocorr(1):.3f}"), ("0.365", "0.179", "0.185"))

print("\n== one real return, and the days after a large one ==")
d0, d1 = pd.Timestamp("2020-03-12"), pd.Timestamp("2020-03-13")
p("SPY return of 13 March 2020 / of the day before", f"{r[d1]:+.2%} / {r[d0]:+.2%}")
check((f"{r[d1]:+.2%}", f"{r[d0]:+.2%}"), ("+8.55%", "-9.57%"))
far = r.shift(1).abs() > 0.05          # days that followed a move bigger than 5%
p("days after a >5% move / opposite sign / of them in 2020",
  f"{far.sum()} / {(far & (r * r.shift(1) < 0)).sum()} / {(far & (r.index.year == 2020)).sum()}")
check((int(far.sum()), int((far & (r * r.shift(1) < 0)).sum()), int((far & (r.index.year == 2020)).sum())), (14, 10, 11))
# the same lag-1 autocorrelation with those days left out: each day beside the day before, as a pair
spy_pairs = pd.DataFrame({"today": r, "before": r.shift(1)}).dropna()
rest = spy_pairs[~far[spy_pairs.index]]
p("lag-1 autocorrelation: all pairs / without the days after a >5% move", f"{spy_pairs.today.corr(spy_pairs.before):+.3f} / {rest.today.corr(rest.before):+.3f}")
check((len(spy_pairs) - len(rest), f"{spy_pairs.today.corr(spy_pairs.before):+.3f}", f"{rest.today.corr(rest.before):+.3f}"), (14, "-0.158", "-0.013"))
p("median size of a daily move", f"{r.abs().median():.2%}")
check((f"{r.abs().median():.2%}", f"{max(abs(v) for v in ac_ret):.3f}", min(ac_abs) > 0.051), ("0.60%", "0.158", True))

print("\n== shuffle test: how big can lag-1 autocorrelation be by luck? ==")
rng = np.random.default_rng(0)
shuffled = np.array([pd.Series(rng.permutation(r.values)).autocorr(1) for _ in range(1000)])
band = np.quantile(np.abs(shuffled), 0.95)
p("1,000 shuffles of the same returns: 95% of |lag-1 autocorr| below", f"{band:.3f}")
p("absolute returns, lag 1, in shuffles (95% below)",
  f"{np.quantile(np.abs([pd.Series(np.abs(rng.permutation(r.values))).autocorr(1) for _ in range(1000)]), 0.95):.3f}")
p("the formula for the same number of days: 1.96 / sqrt(1466)", f"{luck_band(n):.3f}")
check((f"{band:.3f}", f"{luck_band(n):.3f}"), ("0.051", "0.051"))


def luck(x, flip_signs):
    """The size of lag-1 autocorrelation that luck stays under in 95% of 1,000 runs. Shuffling
    destroys all order; flipping signs keeps each day's size in place, so big days stay bunched."""
    g = np.random.default_rng(0)
    v = x.values
    runs = [pd.Series(np.abs(v) * g.choice([-1, 1], len(v)) if flip_signs else g.permutation(v)).autocorr(1)
            for _ in range(1000)]
    return np.quantile(np.abs(runs), 0.95)


for label, x in [("all days", r), ("2020 alone", r["2020"]), ("2021 on", no2020)]:
    p(f"{label}: shuffle band / sign-flip band", f"{luck(x, False):.3f} / {luck(x, True):.3f}")
p("lags 1-20 where the return autocorrelation is outside the shuffle band", sum(abs(v) > band for v in ac_ret))
check([f"{luck(x, False):.3f}" for x in (r, r["2020"], no2020)], ["0.051", "0.117", "0.057"])
check([f"{luck(x, True):.3f}" for x in (r, r["2020"])], ["0.136", "0.276"])
check(sum(abs(v) > band for v in ac_ret), 12)

print("\n== volatility clustering ==")
big = r.abs() >= r.abs().quantile(0.95)
by_month = big.groupby(r.index.to_period("M")).sum().sort_values(ascending=False)
p("days in the top 5% of |return|", int(big.sum()))
p("of those, in the two busiest months", f"{int(by_month.iloc[:2].sum())}  ({', '.join(str(m) for m in by_month.index[:2])})")
n_months = r.index.to_period("M").nunique()
p(f"months out of {n_months} with none of them", n_months - int((by_month > 0).sum()))
nxt = r.abs().shift(-1)
p("mean |return| next day: after a top-5% day / after any other day",
  f"{nxt[big].mean():.2%} / {nxt[~big].mean():.2%}")
check((int(big.sum()), int(by_month.iloc[:2].sum()), n_months - int((by_month > 0).sum()), n_months), (74, 25, 47, 70))
check((f"{nxt[big].mean():.2%}", f"{nxt[~big].mean():.2%}"), ("2.07%", "0.80%"))

print("\n== rolling 20-day volatility, annualised ==")
vol = r.rolling(20).std() * np.sqrt(252) * 100
p("whole-sample volatility (% a year)", f"{r.std() * np.sqrt(252) * 100:.1f}")
p("20-day volatility: lowest / highest (% a year)", f"{vol.min():.1f} ({vol.idxmin():%Y-%m-%d}) / {vol.max():.1f} ({vol.idxmax():%Y-%m-%d})")
check((f"{r.std() * np.sqrt(252) * 100:.1f}", f"{vol.min():.1f}", f"{vol.max():.1f}"), ("20.9", "5.4", "93.2"))
p("20-day volatility: highest, per day (%)", f"{vol.max() / np.sqrt(252):.2f}")
check(f"{vol.max() / np.sqrt(252):.2f}", "5.87")           # the same peak, per day
check(f"{5.87 * np.sqrt(252):.1f}", "93.2")                # the digits the post shows redo to the yearly figure
check((f"{vol.idxmax():%Y-%m}", f"{vol.idxmin():%Y-%m}"), ("2020-03", "2024-07"))

print("\n== trailing against centred 20-day moving average, 2020 ==")
trail = px.rolling(20).mean()
centred = px.rolling(20, center=True).mean()
low = px["2020-02":"2020-05"].idxmin()
t_up = trail["2020-03":].diff().gt(0).idxmax()
c_up = centred["2020-03":].diff().gt(0).idxmax()
p("SPY low of 2020", f"{low:%Y-%m-%d}")
p("centred average starts rising on / trailing average starts rising on", f"{c_up:%Y-%m-%d} / {t_up:%Y-%m-%d}")
p("days the centred average 'knew' before the trailing one", f"{len(px[c_up:t_up]) - 1}")
p("trading days from the low to the day the centred average starts rising", f"{len(px[low:c_up]) - 1}")
p("centred average on the low needs prices up to", f"{px.index[px.index.get_loc(low) + 9]:%Y-%m-%d}")
check((f"{c_up:%m-%d}", f"{t_up:%m-%d}", len(px[c_up:t_up]) - 1), ("03-26", "04-08", 9))
check(f"{px.index[px.index.get_loc(c_up) + 9]:%m-%d}", "04-08")     # last price the centred 26 March uses

# ------------------------------------------------------------------ charts ----
cs.apply()


def panel():
    fig, ax = plt.subplots(figsize=(8, 4.4))
    return fig, ax


# 1. the made-up twelve days: a centred window sees a wild day before it happens
fig, ax = panel()
cs.title(ax, "Twelve made-up days: the size of each return and two 3-day averages of it")
ax.bar(size.index, size, 0.6, color=cs.GREY, label="size of the day's return")
ax.plot(trail3.index, trail3, color=cs.MAROON, marker="o", label="trailing average: the day and the two days before it")
ax.plot(centre3.index, centre3, color=cs.BLUE, marker="o", label="centred average: the day before, the day and the day after")
ax.set_xticks(list(size.index))
ax.set_xlabel("Day")
ax.set_ylabel("Size of the daily return (%)")
ax.set_ylim(0, 6.4)
cs.note(ax, f"day 6: centred average {centre3[6]:.2f},\ntrailing average {trail3[6]:.2f}", (6, centre3[6]), (-70, 44), dot=False)
cs.note(ax, "day 7: the first wild day", (7, size[7]), (-24, 34), dot=False)
ax.legend()
cs.save(fig, OUT / "made-up.svg")

# 2. each close against the close the day before
fig, ax = panel()
cs.title(ax, "SPY's close against the close the day before, 2020 to 2025")
ax.scatter(px.shift(1), px, s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one trading day")
ends = [px.min(), px.max()]
ax.plot(ends, ends, color=cs.INK, lw=0.8, ls="--", label="_")
cs.note(ax, "dashed line: the same close\nas the day before", (560, 560), (24, -30), dot=False)
cs.note(ax, f"lag-1 autocorrelation: {ac_price[0]:.3f}", (330, 330), (40, -50), dot=False)
ax.set_xlabel("Close the day before (dollars)")
ax.set_ylabel("Close that day (dollars)")
cs.save(fig, OUT / "scatter-close.svg")

# 3. each return against the return the day before
fig, ax = panel()
cs.title(ax, "SPY's daily return against the return the day before, 2020 to 2025")
ax.scatter(r.shift(1) * 100, r * 100, s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one trading day")
ax.set_xlabel("Return the day before (%)")
ax.set_ylabel("Return that day (%)")
ax.axhline(0, color=cs.INK, lw=0.6, label="_")
ax.axvline(0, color=cs.INK, lw=0.6, label="_")
ax.set_ylim(-14.5, 14.5)                               # room for the corner labels
opposite = int((far & (r * r.shift(1) < 0)).sum())
ax.scatter(r.shift(1)[far] * 100, r[far] * 100, s=22, color=cs.MAROON, zorder=4,
           label=f"day after a return larger than 5%, up or down: {opposite} of {int(far.sum())} had the opposite sign")
for x_at, y_at, words, side in [(0.02, 0.96, "fell, then rose", "left"), (0.98, 0.04, "rose, then fell", "right")]:
    ax.text(x_at, y_at, words, transform=ax.transAxes, ha=side, va="top" if y_at > 0.5 else "bottom",
            fontsize=9, gid="chart-note")
before = r.shift(1)[d1]
cs.note(ax, f"{d1:%-d %b %Y}: {r[d1]:+.2%}\nafter {before:+.2%}".replace("-", "\u2212"),
        (before * 100, r[d1] * 100), (30, 8), dot=False)
ax.legend()
cs.save(fig, OUT / "scatter-returns.svg")

# 4. autocorrelation by lag: returns and their sizes
fig, ax = panel()
cs.title(ax, "Autocorrelation of SPY's daily returns and of their sizes, by lag")
x = np.array(LAGS)
w = 0.38
ax.bar(x - w / 2, ac_ret, w, color=cs.MAROON, label="daily return")
ax.bar(x + w / 2, ac_abs, w, color=cs.BLUE, label="size of the daily return")
ax.axhline(luck_band(n), color=cs.INK, lw=0.8, ls="--")
ax.axhline(-luck_band(n), color=cs.INK, lw=0.8, ls="--", label=f"luck band (\u00b1{luck_band(n):.3f})")
ax.set_xticks(x[::2])
ax.set_xlabel("Lag (trading days)")
ax.set_ylabel("Autocorrelation (\u22121 to 1)")
ax.set_ylim(-0.26, 0.52)
cs.note(ax, f"{ac_abs[0]:.3f} at lag 1", (1 + w / 2, ac_abs[0]), (20, 24), dot=False)
cs.note(ax, f"{ac_abs[-1]:.3f} at lag 20", (20 + w / 2, ac_abs[-1]), (-8, 30), dot=False)
cs.note(ax, f"\u2212{abs(ac_ret[0]):.3f} at lag 1", (1 - w / 2, ac_ret[0]), (30, -10), dot=False)
ax.legend()
cs.save(fig, OUT / "lags.svg")

# 5. clustering
fig, ax = panel()
cs.title(ax, "SPY's daily returns, with the 20-day volatility drawn above and below zero")
ax.plot(r.index, r * 100, color=cs.MAROON, lw=0.7, label="daily return")
ax.plot(vol.index, vol / np.sqrt(252), color=cs.BLUE, lw=1.2, label="volatility of the last 20 days, per day")
ax.plot(vol.index, -vol / np.sqrt(252), color=cs.BLUE, lw=1.2, label="_")
ax.set_xlabel("Date")
ax.set_ylabel("Daily return (%)")
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-04-30"), color=cs.AMBER, alpha=0.22, lw=0,
           label=f"March and April 2020: {int(by_month.iloc[:2].sum())} of the {int(big.sum())} largest returns")
wide, narrow = vol.idxmax(), vol.idxmin()
cs.note(ax, f"highest: {vol.max() / np.sqrt(252):.2f}% a day\n({vol.max():.1f}% a year)", (wide, vol.max() / np.sqrt(252)), (46, 6))
cs.note(ax, f"lowest, {narrow:%b %Y}:\n{vol.min():.1f}% a year", (narrow, vol.min() / np.sqrt(252)), (-6, 46))
ax.legend()
cs.save(fig, OUT / "clusters.svg")

# 6. the window
fig, ax = panel()
cs.title(ax, "Two 20-day averages of SPY's close at the 2020 low: trailing and centred")
seg = slice("2020-02-01", "2020-06-30")
ax.plot(px[seg].index, px[seg], color=cs.GREY, lw=1, label="SPY close")
ax.plot(trail[seg].index, trail[seg], color=cs.MAROON, label="trailing average: the day and 19 days before")
ax.plot(centred[seg].index, centred[seg], color=cs.BLUE, label="centred average: 10 days before, the day, 9 after")
ax.axvline(low, color=cs.INK, lw=0.8, ls="--")
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Close (dollars)")
ax.set_ylim(152, 316)                                  # room under the curves for the labels
ax.axvspan(c_up, t_up, color=cs.AMBER, alpha=0.18, lw=0, label=f"{len(px[c_up:t_up]) - 1} trading days between the two")
cs.note(ax, f"low, {low:%-d %b}", (low, px[low]), (-24, -14))
cs.note(ax, f"{c_up:%-d %b}: centred\naverage starts rising", (c_up, centred[c_up]), (16, -52))
cs.note(ax, f"{t_up:%-d %b}: trailing\naverage starts rising", (t_up, trail[t_up]), (44, -24))
ax.legend()
cs.save(fig, OUT / "windows.svg")
