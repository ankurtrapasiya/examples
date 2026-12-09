# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and chart for the post "Oscillators: RSI, stochastic and PPO put the recent move on a fixed scale".

One company: Netflix (NFLX). Prices: one year of adjusted closes to 26 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py
and kept in prices.csv next to this file. Yahoo Finance's closes are already adjusted for the
10-for-1 split of 17 November 2025 (splits.csv), so the closes before it are one tenth of the
quoted prices. The stochastic's lowest low and highest high come from the day's lows and highs in
ohlcv.csv (same download with --ohlcv, also split-adjusted; its closes equal prices.csv's).
Indicators only: no trading rule is run.
Run:  uv run examples/rsi-stochastic-ppo/oscillators.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("rsi-stochastic-ppo")
N = 14


def p(label, value):
    print(f"{label:<66} {value}")


def wilder(close, n=N):
    """Average gain and loss: a plain mean of the first n changes, then (previous * (n-1) + today) / n."""
    change = close.diff()
    gain, loss = change.clip(lower=0), (-change).clip(lower=0)
    g, l = pd.Series(float("nan"), close.index), pd.Series(float("nan"), close.index)
    g.iloc[n], l.iloc[n] = gain.iloc[1:n + 1].mean(), loss.iloc[1:n + 1].mean()
    for i in range(n + 1, len(close)):
        g.iloc[i] = (g.iloc[i - 1] * (n - 1) + gain.iloc[i]) / n
        l.iloc[i] = (l.iloc[i - 1] * (n - 1) + loss.iloc[i]) / n
    return g, l


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True)["NFLX"].round(2)
bars = pd.read_csv(Path(__file__).with_name("ohlcv.csv"), index_col="date", parse_dates=True).round(2)
hi, lo = bars["high"], bars["low"]
assert (bars.index == px.index).all() and (bars["close"] - px).abs().max() < 0.006
change = px.diff()
gain, loss = change.clip(lower=0), (-change).clip(lower=0)
avg_gain, avg_loss = wilder(px)
rsi = 100 - 100 / (1 + avg_gain / avg_loss)
lo14, hi14 = lo.rolling(N).min(), hi.rolling(N).max()
k = 100 * (px - lo14) / (hi14 - lo14)
d = k.rolling(3).mean()
e12, e26 = px.ewm(span=12, adjust=False).mean(), px.ewm(span=26, adjust=False).mean()
ppo = 100 * (e12 - e26) / e26
signal = ppo.ewm(span=9, adjust=False).mean()
day = lambda t: f"{t.day} {t:%b}"
minus = lambda s: s.replace("-", "−")

# ------------------------------------------------------------ the table ----
last = px.index[-1]
rows = px.index[-(N + 1):]          # 15 closes: 14 changes, and the last 14 closes for %K
print("== Table 1: low, high, close, change, RSI, %K, PPO ==")
for t in rows:
    p(f"{day(t)}: low / high / close / change / RSI / %K / PPO",
      f"{lo[t]:.2f} / {hi[t]:.2f} / {px[t]:.2f} / {change[t]:+.2f} / {rsi[t]:.1f} / {k[t]:.1f} / {ppo[t]:+.2f}")
p("first / last day of prices / number of closes", f"{px.index[0]:%d %B %Y} / {last:%d %B %Y} / {len(px)}")
p("lowest close of the year (day)", f"{px.min():.2f} ({day(px.idxmin())} {px.idxmin():%Y})")
p("highest close of the year (day)", f"{px.max():.2f} ({day(px.idxmax())} {px.idxmax():%Y})")
p("price change over the year", f"{100 * (px.iloc[-1] / px.iloc[0] - 1):+.1f}%")

# ------------------------------------------------------------ RSI by hand ----
print("\n== RSI on the last day ==")
prev = px.index[-2]
p(f"{day(prev)}: average gain / average loss", f"{avg_gain[prev]:.4f} / {avg_loss[prev]:.4f}")
p(f"{day(last)}: change, so gain / loss", f"{change[last]:+.2f}, {gain[last]:.2f} / {loss[last]:.2f}")
g_new = (13 * round(avg_gain[prev], 4) + gain[last]) / 14
l_new = (13 * round(avg_loss[prev], 4) + loss[last]) / 14
p(f"{day(last)}: (13 x gain avg + gain) / 14, (13 x loss avg + loss) / 14", f"{g_new:.4f} / {l_new:.4f}")
rs = round(g_new, 4) / round(l_new, 4)
p(f"{day(last)}: RS = average gain / average loss", f"{rs:.4f}")
p(f"{day(last)}: RSI = 100 - 100 / (1 + RS)", f"{100 - 100 / (1 + round(rs, 4)):.2f}")
p(f"{day(last)}: RSI from unrounded averages", f"{rsi[last]:.2f}")
assert abs(g_new - avg_gain[last]) < 1e-4 and abs(l_new - avg_loss[last]) < 1e-4
assert abs(100 - 100 / (1 + rs) - rsi[last]) < 0.01

# The plain average of the last 14 gains and losses, without the smoothing.
w = rows[1:]
sg, sl = gain[w].sum(), loss[w].sum()
p("last 14 changes: sum of gains / sum of losses", f"{sg:.2f} / {sl:.2f}")
p("last 14 changes: plain average gain / loss", f"{sg / 14:.4f} / {sl / 14:.4f}")
plain = 100 - 100 / (1 + sg / sl)
p("RSI from the plain 14-day averages", f"{plain:.2f}")
p("days with a gain / with a loss among the 14", f"{(gain[w] > 0).sum()} / {(loss[w] > 0).sum()}")
assert abs(round(sg, 2) - sg) < 1e-9 and len(w) == 14

# ------------------------------------------------------------ RSI on the year ----
print("\n== RSI through the year ==")
valid = rsi.dropna()
p("days with an RSI (the first 14 changes start the averages)", len(valid))
p("first day with an RSI", f"{day(valid.index[0])} {valid.index[0]:%Y}")
p("RSI above 70 / below 30, share of those days", f"{100 * (valid > 70).mean():.1f}% / {100 * (valid < 30).mean():.1f}%")
p("RSI above 50 / below 50, share of those days", f"{100 * (valid > 50).mean():.1f}% / {100 * (valid < 50).mean():.1f}%")
p("RSI above 70 / below 30, number of days", f"{(valid > 70).sum()} / {(valid < 30).sum()}")
p("RSI lowest (day) / highest (day)", f"{valid.min():.1f} ({day(valid.idxmin())} {valid.idxmin():%Y}) / {valid.max():.1f} ({day(valid.idxmax())} {valid.idxmax():%Y})")
# warm-up: start the same chain 60 days later and compare the last day
lg, ll = wilder(px.iloc[60:])
late = 100 - 100 / (1 + lg / ll)
p("RSI on the last day if the chain starts 60 trading days later", f"{late.iloc[-1]:.2f}")

# ------------------------------------------------------------ stochastic ----
print("\n== stochastic on the last day ==")
wh, wl = hi[w], lo[w]
p("highest high of the 14 (day) / lowest low (day)", f"{wh.max():.2f} ({day(wh.idxmax())}) / {wl.min():.2f} ({day(wl.idxmin())})")
p(f"{day(last)}: close - lowest / highest - lowest", f"{px[last] - wl.min():.2f} / {wh.max() - wl.min():.2f}")
p(f"{day(last)}: %K = 100 x (close - lowest) / (highest - lowest)", f"{k[last]:.1f}")
p(f"{day(last)}: %K of the three last days / %D", f"{k.iloc[-3]:.1f}, {k.iloc[-2]:.1f}, {k.iloc[-1]:.1f} / {d[last]:.1f}")
t2 = rows[-4]   # 21 Oct: the largest fall in the table
p(f"{day(t2)}: change / %K / RSI", f"{change[t2]:+.2f} / {k[t2]:.1f} / {rsi[t2]:.1f}")
t3 = rows[-5]   # 20 Oct
p(f"{day(t3)}: change / %K / RSI", f"{change[t3]:+.2f} / {k[t3]:.1f} / {rsi[t3]:.1f}")
kv = k.dropna()
p("%K above 80 / below 20, share of days with a %K", f"{100 * (kv > 80).mean():.1f}% / {100 * (kv < 20).mean():.1f}%")
p("%K exactly 0 / exactly 100, number of days", f"{(kv == 0).sum()} / {(kv == 100).sum()} of {len(kv)}")
p("%K below 5 / below 10, number of days", f"{(kv < 5).sum()} / {(kv < 10).sum()} of {len(kv)}")
newlow = px <= px.rolling(N).min()
p("days the close was the lowest close of 14, and their %K (lowest / highest / mean)",
  f"{newlow[kv.index].sum()}: {kv[newlow[kv.index]].min():.1f} / {kv[newlow[kv.index]].max():.1f} / {kv[newlow[kv.index]].mean():.1f}")
p("%K lowest (day)", f"{kv.min():.1f} ({day(kv.idxmin())} {kv.idxmin():%Y})")

# ------------------------------------------------------------ PPO by hand ----
print("\n== PPO on the last day ==")
p(f"{day(prev)}: 12-day EMA / 26-day EMA", f"{e12[prev]:.3f} / {e26[prev]:.3f}")
a12, a26 = 2 / 13, 2 / 27
n12 = round(e12[prev], 3) + a12 * (px[last] - round(e12[prev], 3))
n26 = round(e26[prev], 3) + a26 * (px[last] - round(e26[prev], 3))
p("weights 2/13 / 2/27", f"{a12:.5f} / {a26:.5f}")
p(f"{day(last)}: 12-day EMA / 26-day EMA", f"{n12:.3f} / {n26:.3f}")
gap = round(n12, 3) - round(n26, 3)
p(f"{day(last)}: MACD = gap in dollars", f"{gap:+.3f}")
p(f"{day(last)}: PPO = 100 x gap / 26-day EMA", f"{100 * gap / round(n26, 3):+.2f}%")
p(f"{day(last)}: gap / 12-day EMA (the shorter average)", f"{100 * gap / round(n12, 3):+.2f}%")
p(f"{day(last)}: signal (9-day EMA of PPO) / histogram", f"{signal[last]:+.2f}% / {ppo[last] - signal[last]:+.2f}%")
assert abs(n12 - e12[last]) < 1e-3 and abs(n26 - e26[last]) < 1e-3
p("PPO above 0, share of days / lowest (day) / highest (day)",
  f"{100 * (ppo > 0).mean():.1f}% / {ppo.min():+.2f} ({day(ppo.idxmin())}) / {ppo.max():+.2f} ({day(ppo.idxmax())})")
p("highest / lowest MACD in dollars, with its close", f"{(e12 - e26).max():+.2f} ({px[(e12 - e26).idxmax()]:.2f}) / {(e12 - e26).min():+.2f} ({px[(e12 - e26).idxmin()]:.2f})")

# ------------------------------------------------------------ agreement ----
print("\n== how much the three agree, days with all three ==")
both = pd.DataFrame({"rsi": rsi, "k": k, "ppo": ppo}).dropna()
c = both.corr()
p("days", len(both))
p("correlation RSI-%K / RSI-PPO / %K-PPO", f"{c.loc['rsi', 'k']:.2f} / {c.loc['rsi', 'ppo']:.2f} / {c.loc['k', 'ppo']:.2f}")

# ------------------------------------------------------------ chart ----
cs.apply()
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(8, 3.8 * 4))
fmt = mdates.DateFormatter("%b %Y")
for ax in (ax1, ax2, ax3, ax4):
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.set_xlabel("Day")

ax1.plot(px.index, px, color=cs.MAROON, label="Netflix close")
ax1.set_ylabel("Close (dollars)")
cs.title(ax1, "Netflix's close, October 2025 to October 2026", 1)
cs.note(ax1, f"{day(last)}: ${px[last]:.2f}, the year's lowest close", (last, px[last]), (-270, -18))
ax1.set_ylim(45, None)
ax1.legend()

ax2.plot(rsi.index, rsi, color=cs.MAROON, label="RSI, 14 days")
for y in (70, 30):
    ax2.axhline(y, color=cs.GREY, lw=0.8, ls="--")
ax2.set_ylim(0, 100)
ax2.set_ylabel("RSI (0 to 100)")
cs.title(ax2, f"RSI: below 30 on {(valid < 30).sum()} days, above 70 on {(valid > 70).sum()}", 2)
cs.note(ax2, f"lowest, {day(valid.idxmin())}: {valid.min():.1f}", (valid.idxmin(), valid.min()), (-150, -12))
cs.note(ax2, f"highest, {day(valid.idxmax())}: {valid.max():.1f}", (valid.idxmax(), valid.max()), (14, 4))
cs.note(ax2, f"{day(last)}: {rsi[last]:.1f}", (last, rsi[last]), (-50, -45))
ax2.legend()

ax3.plot(k.index, k, color=cs.MAROON, label="%K, 14 days")
ax3.plot(d.index, d, color=cs.BLUE, label="%D, 3-day average of %K")
for y in (80, 20):
    ax3.axhline(y, color=cs.GREY, lw=0.8, ls="--")
ax3.set_ylim(-40, 105)
ax3.set_yticks(range(0, 101, 20))
ax3.set_ylabel("Stochastic (0 to 100)")
assert (kv == 0).sum() == 0  # the title says "never 0"
cs.title(ax3, f"Stochastic %K: below 10 on {(kv < 10).sum()} of {len(kv)} days, never 0", 3)
cs.note(ax3, f"{day(last)}: {k[last]:.1f}", (last, k[last]), (-80, -30))
ax3.legend()

ax4.plot(ppo.index, ppo, color=cs.MAROON, label="PPO, 12-day and 26-day")
ax4.plot(signal.index, signal, color=cs.BLUE, label="signal, 9-day average of the PPO")
ax4.axhline(0, color=cs.GREY, lw=0.8)
ax4.set_ylabel("PPO (% of the 26-day average)")
cs.title(ax4, "PPO: the 12-day average's gap to the 26-day one, in % of the 26-day one", 4)
cs.note(ax4, minus(f"{day(last)}: {ppo[last]:.2f}%"), (last, ppo[last]), (-60, -40))
ax4.set_ylim(-8, None)
ax4.legend()

for ax in (ax1, ax2, ax3, ax4):
    ax.set_xlim(px.index[0], px.index[-1])   # same dates on every panel, ending at the last close
cs.save(fig, OUT / "oscillators.svg")
print(f"\nchart -> {OUT / 'oscillators.svg'}")
