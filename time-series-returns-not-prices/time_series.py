# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Time series: returns are the data, prices are not".

Autocorrelation of prices, returns and absolute returns; a shuffle test for what "no
autocorrelation" looks like; volatility clustering; a trailing against a centred moving average.
All on SPY, 2020-2025, from the blog's shared prices.
Run:  uv run examples/time-series-returns-not-prices/time_series.py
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


def p(label, value):
    print(f"{label:<64} {value}")


def check(got, want):
    """Fail the run if a number the post states has moved. `want` is the text as the post prints it."""
    assert got == want, f"the post says {want}, the data gives {got}"


px = md.prices()["SPY"]
r = md.daily_returns(md.prices())["SPY"]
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

print("\n== six rows: what lag 1 pairs together ==")
pct = (r * 100).round(2)
six = pd.DataFrame({"close": px.loc[r.index], "today": pct, "lag1": pct.shift(1)}).loc["2020-03-12":"2020-03-19"]
for day, row in six.iterrows():
    print(f"{day:%Y-%m-%d}  {row.close:7.2f}  {row.today:+6.2f}  {row.lag1:+6.2f}")
# rounded first, so the products match what a reader gets from the two-decimal differences in the post
dx, dy = (six.today - six.today.mean()).round(2), (six.lag1 - six.lag1.mean()).round(2)
print((pd.DataFrame({"today-avg": dx, "lag1-avg": dy, "product": dx * dy})).round(2).to_string())
p("averages: return today / day before", f"{six.today.mean():.2f} / {six.lag1.mean():.2f}")
p("sum of products / sums of squares", f"{(dx * dy).round(2).sum():.2f} / {(dx ** 2).sum():.2f} / {(dy ** 2).sum():.2f}")
p("correlation over the six rows", f"{six.today.corr(six.lag1):.2f}")
check(list(six.today), [-9.57, 8.55, -10.94, 5.40, -5.06, 0.21])
check(list(six.lag1), [-4.87, -9.57, 8.55, -10.94, 5.40, -5.06])
check([f"{v:.2f}" for v in six.close], ["225.60", "244.88", "218.09", "229.86", "218.22", "218.69"])
check(f"{six.today.corr(six.lag1):.2f}", "-0.78")
check([f"{v:.2f}" for v in ((dx * dy).round(2).sum(), (dx ** 2).sum(), (dy ** 2).sum())], ["-247.57", "317.48", "317.53"])

far = r.shift(1).abs() > 0.05          # days that followed a move bigger than 5%
p("days after a >5% move / opposite sign / of them in 2020",
  f"{far.sum()} / {(far & (r * r.shift(1) < 0)).sum()} / {(far & (r.index.year == 2020)).sum()}")
check((int(far.sum()), int((far & (r * r.shift(1) < 0)).sum()), int((far & (r.index.year == 2020)).sum())), (14, 10, 11))
p("median size of a daily move", f"{r.abs().median():.2%}")
check((f"{r.abs().median():.2%}", f"{max(abs(v) for v in ac_ret):.3f}", min(ac_abs) > 0.051), ("0.60%", "0.158", True))

print("\n== shuffle test: how big can lag-1 autocorrelation be by luck? ==")
rng = np.random.default_rng(0)
shuffled = np.array([pd.Series(rng.permutation(r.values)).autocorr(1) for _ in range(1000)])
band = np.quantile(np.abs(shuffled), 0.95)
p("1,000 shuffles of the same returns: 95% of |lag-1 autocorr| below", f"{band:.3f}")
p("absolute returns, lag 1, in shuffles (95% below)",
  f"{np.quantile(np.abs([pd.Series(np.abs(rng.permutation(r.values))).autocorr(1) for _ in range(1000)]), 0.95):.3f}")
check(f"{band:.3f}", "0.051")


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
check([f"{luck(x, True):.2f}" for x in (r, r["2020"])], ["0.14", "0.28"])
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
check(f"{vol.max() / np.sqrt(252):.1f}", "5.9")             # the same peak, per day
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
p("centred average on the low needs prices up to", f"{px.index[px.index.get_loc(low) + 9]:%Y-%m-%d}")
check((f"{c_up:%m-%d}", f"{t_up:%m-%d}", len(px[c_up:t_up]) - 1), ("03-26", "04-08", 9))
check(f"{px.index[px.index.get_loc(c_up) + 9]:%m-%d}", "04-08")     # last price the centred 26 March uses

# ------------------------------------------------------------------ charts ----
cs.apply()


def panels(n):
    """A figure of n stacked panels, always returned as a list."""
    fig, axes = plt.subplots(n, 1, figsize=(8, 3.8 * n), squeeze=False)
    return fig, list(axes[:, 0])


# 1. the data itself
fig, (a1, a2) = panels(2)
cs.title(a1, "SPY closing price, one point per trading day", 1)
a1.plot(px.index, px, color=cs.MAROON, lw=1.1, label="SPY closing price")
a1.set_xlabel("Date")
a1.set_ylabel("Price (dollars)")
a1.set_ylim(125, 735)
cs.note(a1, f"start ${px.iloc[0]:.0f}", (px.index[0], px.iloc[0]), (12, 42))
cs.note(a1, f"low ${px.min():.0f}, {px.idxmin():%-d %b %Y}", (px.idxmin(), px.min()), (28, -8))
cs.note(a1, f"end ${px.iloc[-1]:.0f}", (px.index[-1], px.iloc[-1]), (-30, 6))
cs.title(a2, "The same days as returns: each day's change from the day before", 2)
a2.plot(r.index, r * 100, color=cs.MAROON, lw=0.7, label="daily return")
a2.set_xlabel("Date")
a2.set_ylabel("Daily return (%)")
day = pd.Timestamp("2020-03-13")                      # the day the formula works through
cs.note(a2, f"{day:%-d %b %Y}: {r[day]:+.2%}", (day, r[day] * 100), (34, 4))
cs.save(fig, OUT / "prices.svg")

# 2. each day against the day before
fig, (a1, a2) = panels(2)
cs.title(a1, f"Price against the day before's price: autocorrelation {ac_price[0]:.3f}", 1)
a1.scatter(px.shift(1), px, s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one trading day")
a1.set_xlabel("Closing price the day before (dollars)")
a1.set_ylabel("Closing price that day (dollars)")
ends = [px.min(), px.max()]
a1.plot(ends, ends, color=cs.INK, lw=0.8, ls="--", label="_")
cs.note(a1, "dashed line: same price\nas the day before", (560, 560), (24, -30), dot=False)
cs.title(a2, f"Return against the day before's return: autocorrelation {ac_ret[0]:.3f}", 2)
a2.scatter(r.shift(1) * 100, r * 100, s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one trading day")
a2.set_xlabel("Return the day before (%)")
a2.set_ylabel("Return that day (%)")
a2.axhline(0, color=cs.INK, lw=0.6, label="_")
a2.axvline(0, color=cs.INK, lw=0.6, label="_")
a2.set_ylim(-14.5, 14.5)                               # room for the corner labels
opposite = int((far & (r * r.shift(1) < 0)).sum())
a2.scatter(r.shift(1)[far] * 100, r[far] * 100, s=22, color=cs.MAROON, zorder=4,
           label=f"day after a move over 5%: {opposite} of {int(far.sum())} went the other way")
for x_at, y_at, words, side in [(0.02, 0.96, "fell, then rose", "left"), (0.98, 0.04, "rose, then fell", "right")]:
    a2.text(x_at, y_at, words, transform=a2.transAxes, ha=side, va="top" if y_at > 0.5 else "bottom",
            fontsize=9, gid="chart-note")
day = pd.Timestamp("2020-03-13")
before = r.shift(1)[day]
cs.note(a2, f"{day:%-d %b %Y}: {r[day]:+.2%}\nafter {before:+.2%}".replace("-", "\u2212"),
        (before * 100, r[day] * 100), (30, 8), dot=False)
a2.legend()
cs.save(fig, OUT / "yesterday.svg")

# 3. clustering
fig, (a1, a2) = panels(2)
cs.title(a1, "How closely a day follows the day k trading days earlier", 1)
x = np.array(LAGS)
w = 0.38
a1.bar(x - w / 2, ac_ret, w, color=cs.MAROON, label="daily return")
a1.bar(x + w / 2, ac_abs, w, color=cs.BLUE, label="size of daily return, sign dropped")
a1.axhline(band, color=cs.INK, lw=0.8, ls="--")
a1.axhline(-band, color=cs.INK, lw=0.8, ls="--", label=f"luck band (±{band:.2f})")
a1.set_xticks(x[::2])
a1.set_xlabel("Lag k (trading days)")
a1.set_ylabel("Autocorrelation (−1 to 1)")
a1.set_ylim(-0.26, 0.52)
cs.note(a1, f"{ac_abs[0]:.3f} at lag 1", (1 + w / 2, ac_abs[0]), (20, 24), dot=False)
cs.note(a1, f"{ac_abs[-1]:.3f} at lag 20", (20 + w / 2, ac_abs[-1]), (-8, 30), dot=False)
cs.note(a1, f"\u2212{abs(ac_ret[0]):.3f} at lag 1", (1 - w / 2, ac_ret[0]), (30, -10), dot=False)
a1.legend()
cs.title(a2, "SPY daily returns: the big moves arrive in bunches", 2)
a2.plot(r.index, r * 100, color=cs.MAROON, lw=0.7, label="daily return")
a2.plot(vol.index, vol / np.sqrt(252), color=cs.BLUE, lw=1.2, label="typical daily move, last 20 days")
a2.plot(vol.index, -vol / np.sqrt(252), color=cs.BLUE, lw=1.2, label="_")
a2.set_xlabel("Date")
a2.set_ylabel("Daily return (%)")
a2.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-04-30"), color=cs.AMBER, alpha=0.22, lw=0,
           label=f"March and April 2020: {int(by_month.iloc[:2].sum())} of the {int(big.sum())} biggest days")
wide, narrow = vol.idxmax(), vol.idxmin()
cs.note(a2, f"widest: {vol.max() / np.sqrt(252):.1f}% a day\n({vol.max():.1f}% a year)", (wide, vol.max() / np.sqrt(252)), (46, 6))
cs.note(a2, f"narrowest, {narrow:%b %Y}:\n{vol.min():.1f}% a year", (narrow, vol.min() / np.sqrt(252)), (-6, 46))
a2.legend()
cs.save(fig, OUT / "clusters.svg")

# 4. the window
fig, (a1,) = panels(1)
cs.title(a1, "Two 20-day averages at the 2020 low: one uses the future")
seg = slice("2020-02-01", "2020-06-30")
a1.plot(px[seg].index, px[seg], color=cs.GREY, lw=1, label="SPY price")
a1.plot(trail[seg].index, trail[seg], color=cs.MAROON, label="trailing average (last 20 days)")
a1.plot(centred[seg].index, centred[seg], color=cs.BLUE, label="centred average (days on both sides)")
a1.axvline(low, color=cs.INK, lw=0.8, ls="--")
a1.set_xlabel("Date (2020)")
a1.set_ylabel("Price (dollars)")
a1.set_ylim(152, 316)                                  # room under the curves for the labels
a1.axvspan(c_up, t_up, color=cs.AMBER, alpha=0.18, lw=0, label=f"{len(px[c_up:t_up]) - 1} trading days between the two turns")
cs.note(a1, f"low, {low:%-d %b}", (low, px[low]), (-24, -14))
cs.note(a1, f"{c_up:%-d %b}: centred\naverage turns up", (c_up, centred[c_up]), (16, -52))
cs.note(a1, f"{t_up:%-d %b}: trailing\naverage turns up", (t_up, trail[t_up]), (44, -24))
a1.legend()
cs.save(fig, OUT / "windows.svg")
