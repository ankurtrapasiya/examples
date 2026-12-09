# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and chart for the post "Bollinger Bands: the gap from the average, measured in standard deviations".

One company: Apple (AAPL). Prices: one year of adjusted closes to 23 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
The bands: the 20-day simple average of the close, plus and minus two standard deviations of
the same 20 closes (the population standard deviation, divided by 20). Indicators only: no
trading rule is run here.
Run:  uv run examples/bollinger-bands/bollinger.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("bollinger-bands")
N, K = 20, 2
HAND, CALM_PAIR = "2025-12-01", "2026-07-23"   # the worked day, and the day it is compared with


def p(label, value):
    print(f"{label:<66} {value}")


day = lambda d: f"{d.day} {d:%b} {d:%Y}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True)["AAPL"].round(2)
mid = px.rolling(N).mean()
sd = px.rolling(N).std(ddof=0)          # population: divide by 20, not 19
upper, lower = mid + K * sd, mid - K * sd
pct_b = (px - lower) / (upper - lower)
width = (upper - lower) / mid * 100     # band width, percent of the middle band
ok = pct_b.dropna()

# ------------------------------------------------------------ Table 1 ----
print("== Table 1: ten days, dollars ==")
rows = px.loc["2025-11-21":"2025-12-05"]
assert len(rows) == 10
for d in rows.index:
    where = "above" if pct_b[d] > 1 else "below" if pct_b[d] < 0 else "inside"
    p(f"{day(d)}: close / average / sd / upper / lower / close is",
      f"{px[d]:.2f} / {mid[d]:.2f} / {sd[d]:.2f} / {upper[d]:.2f} / {lower[d]:.2f} / {where}")

# ------------------------------------------------------- one day by hand ----
print("\n== one day by hand ==")
d = pd.Timestamp(HAND)
w = px.loc[:d].iloc[-N:]
p("first and last of the twenty closes", f"{day(w.index[0])} {w.iloc[0]:.2f} ... {day(w.index[-1])} {w.iloc[-1]:.2f}")
p("the twenty closes", " ".join(f"{v:.2f}" for v in w))
total = round(w.sum(), 2)
m = total / N
p("sum of the twenty closes / average (all digits)", f"{total:.2f} / {m:.4f}")
ss = ((w - m) ** 2).sum()
p("sum of squared gaps from the average / divided by 20", f"{ss:.2f} / {ss / N:.3f}")
s = np.sqrt(ss / N)
p("standard deviation (square root), three decimals", f"{s:.3f}")
p("two standard deviations", f"{K * s:.3f}")
p("upper band = average + 2 sd", f"{m:.4f} + {K * s:.3f} = {m + K * s:.2f}")
p("lower band = average - 2 sd", f"{m:.4f} - {K * s:.3f} = {m - K * s:.2f}")
# the sums from the shown digits give the same last digit
assert round(round(m, 4) + round(K * s, 3), 2) == round(upper[d], 2)
assert round(round(m, 4) - round(K * s, 3), 2) == round(lower[d], 2)
assert round(ss / N, 3) == round(round(ss, 2) / N, 3) and round(np.sqrt(round(ss / N, 3)), 3) == round(s, 3)
p("close - upper band", f"{px[d] - upper[d]:.2f}")
p("sample sd (divide by 19) / ratio to the population sd", f"{w.std():.3f} / {w.std() / s:.4f}")
p("upper and lower band with the sample sd", f"{m + K * w.std():.2f} / {m - K * w.std():.2f}")
p("square root of 20/19", f"{np.sqrt(20 / 19):.4f}")

# ------------------------------------------------- same gap, two widths ----
print("\n== the same dollar gap on two days ==")
for t in (HAND, CALM_PAIR):
    t = pd.Timestamp(t)
    gap = px[t] - mid[t]
    p(f"{day(t)}: close / average / gap / sd / gap in sd / %B / width",
      f"{px[t]:.2f} / {mid[t]:.2f} / {gap:+.2f} / {sd[t]:.2f} / {gap / sd[t]:.2f} / {pct_b[t]:.2f} / {width[t]:.2f}%")
    p(f"{day(t)}: upper / lower band", f"{upper[t]:.2f} / {lower[t]:.2f}")
    # the gap divided by the sd, redone from the two-decimal values shown in the post
    assert round(round(gap, 2) / round(sd[t], 2), 2) == round(gap / sd[t], 2)

p("sd on 23 Jul / sd on 1 Dec", f"{sd[CALM_PAIR] / sd[HAND]:.2f}")

# ------------------------------------------------------------ width ----
print("\n== band width over the year, percent of the middle band ==")
p("first price / first day with a band value / days with a band value", f"{day(px.index[0])} / {day(ok.index[0])} / {len(ok)}")
p("narrowest", f"{width.min():.2f}% on {day(width.idxmin())}")
p("widest", f"{width.max():.2f}% on {day(width.idxmax())}")
p("widest / narrowest", f"{width.max() / width.min():.2f}")
p("width = 4 sd / average on the worked day", f"4 x {sd[d]:.3f} / {mid[d]:.4f} = {400 * sd[d] / mid[d]:.2f}%")
nar = width.idxmin()
nxt = px.index[px.index.get_loc(nar) + 1]
p("the day after the narrowest: %B", f"{day(nxt)} {pct_b[nxt]:.2f}")

# --------------------------------------------------- %B and the position ----
print("\n== %B ==")
p(f"{day(d)}: %B = (close - lower) / (upper - lower)",
  f"({px[d]:.2f} - {lower[d]:.2f}) / ({upper[d]:.2f} - {lower[d]:.2f}) = {pct_b[d]:.2f}")
assert round((round(px[d], 2) - round(lower[d], 2)) / (round(upper[d], 2) - round(lower[d], 2)), 2) == round(pct_b[d], 2)

# ------------------------------------------------------ share inside ----
print("\n== where the close sat against the bands ==")
above, below = (ok > 1).sum(), (ok < 0).sum()
inside = len(ok) - above - below
for name, n in (("above the upper band", above), ("inside the bands", inside), ("below the lower band", below)):
    p(name, f"{n} of {len(ok)} days ({100 * n / len(ok):.1f}%)")
assert above + inside + below == len(ok)
p("days outside the bands / one day in", f"{above + below} / {len(ok) / (above + below):.1f}")

# -------------------------------------------------------------- chart ----
cs.apply()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
ax1.plot(px.index, px, color=cs.MAROON, lw=1.4, label="Apple close")
ax1.plot(mid.index, mid, color=cs.BLUE, lw=1.2, label="20-day average (middle band)")
ax1.plot(upper.index, upper, color=cs.GREY, lw=1.0, label="upper band (average + 2 standard deviations)")
ax1.plot(lower.index, lower, color=cs.GREY, lw=1.0, label="lower band (average − 2 standard deviations)")
for t, off in ((HAND, (10, 40)), (CALM_PAIR, (-30, 38))):
    t = pd.Timestamp(t)
    cs.note(ax1, f"{t.day} {t:%b}: ${px[t] - mid[t]:.2f} above the average", (t, px[t]), off)
ax1.set_xlim(px.index[0], px.index[-1])   # stop at the last close, 23 October 2026
ax1.set_ylabel("Price (dollars)")
ax1.set_xlabel("Date")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
cs.title(ax1, "Apple's close and its Bollinger Bands, October 2025 to October 2026", 1)
ax1.legend()

ax2.plot(width.index, width, color=cs.MAROON, lw=1.4, label="band width (% of the middle band)")
for t, off in ((width.idxmin(), (40, -2)), (width.idxmax(), (-14, -4)), (d, (30, 52))):
    cs.note(ax2, f"{t.day} {t:%b}: {width[t]:.2f}%", (t, width[t]), off)
ax2.set_ylabel("Band width (% of the average)")
ax2.set_xlabel("Date")
ax2.set_ylim(0, width.max() * 1.12)
ax2.set_xlim(ax1.get_xlim())   # same dates under both panels
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
cs.title(ax2, "The width of the bands, upper minus lower over the average", 2)
ax2.legend()
cs.save(fig, OUT / "bollinger.svg")
print(f"\nchart -> {OUT / 'bollinger.svg'}")
