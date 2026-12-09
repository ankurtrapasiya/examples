# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Alphas: a formula, a universe and a test of whether it worked".

A universe of three stocks: Tesla (TSLA), Google (GOOGL) and Costco (COST). The rule scores each
stock with minus its return of the day; the scores become weights that add up to zero; the weights
earn the next day's returns; the test is the correlation of the weights with those returns.
Prices: one year of adjusted closes to 27 October 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/alphas-formula-universe-test/alphas.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("alphas-formula-universe-test")
NAMES = {"TSLA": "Tesla", "GOOGL": "Google", "COST": "Costco"}


def p(label, value):
    print(f"{label:<70} {value}")


def weights_from(score):
    """Subtract the day's mean score, then divide by the sum of the sizes: each row adds up to
    zero and its sizes add up to one."""
    gap = score.sub(score.mean(axis=1), axis=0)
    return gap.div(gap.abs().sum(axis=1), axis=0)


def ic(w, r):
    """Information coefficient: the correlation of every weight with the return that followed."""
    return np.corrcoef(w.to_numpy().ravel(), r.to_numpy().ravel())[0, 1]


day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks
three = lambda row, f: " / ".join(f"{v:{f}}" for v in row)

# Prices to the cent and returns to two decimals, as the post's tables show them, so a reader
# can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2).rename(columns=NAMES)
ret = ((px / px.shift(1) - 1) * 100).round(2).dropna()   # daily returns in percent
score = -ret                                             # the rule: minus today's return
w = weights_from(score)
nxt = ret.shift(-1)                                      # each stock's return on the next day
w, nxt = w.iloc[:-1], nxt.iloc[:-1]                      # the last day has no next day
alpha = (w * nxt).sum(axis=1)                            # the alpha's return, in percent, by the day of the forecast
assert w.notna().all().all() and (w.sum(axis=1).abs() < 1e-12).all() and ((w.abs().sum(axis=1) - 1).abs() < 1e-12).all()
assert ((w.abs().max(axis=1) - 0.5).abs() < 1e-12).all()   # three stocks: one is always alone on its side

# ------------------------------------------------------------ the table ----
print("== Table 1: closes in dollars, Tesla / Google / Costco ==")
ten = w.index[-10:]                                      # the last ten forecasts of the year
rows = px.index[px.index.get_loc(ten[0]) - 1:]
for d in rows:
    p(f"{day(d)} {d.year}", three(px.loc[d], ".2f"))
p("closes in the table / forecasts with a next day in it", f"{len(rows)} / {len(ten)}")

# ---------------------------------------------------- one day, by hand ----
d = ten[-1]
n = px.index[px.index.get_loc(d) + 1]
b = px.index[px.index.get_loc(d) - 1]
print(f"\n== {day(d)}: scores, weights and the return of {day(n)} ==")
p(f"Tesla's close on {day(b)} / {day(d)} / return", f"{px.Tesla[b]:.2f} / {px.Tesla[d]:.2f} / {(px.Tesla[d] / px.Tesla[b] - 1) * 100:+.2f}%")
p(f"{day(d)}: returns (%)", three(ret.loc[d], "+.2f"))
p(f"{day(d)}: scores", three(score.loc[d], "+.2f"))
mean = score.loc[d].mean()
gap = score.loc[d] - mean
p(f"{day(d)}: sum of the scores / mean score", f"{score.loc[d].sum():+.2f} / {mean:+.3f}")
p(f"{day(d)}: score minus mean", three(gap, "+.3f"))
p(f"{day(d)}: sum of the sizes", f"{gap.abs().sum():.3f}")
p(f"{day(d)}: weights", three(w.loc[d], "+.3f"))
p(f"{day(d)}: cents in each stock for each dollar held", three(w.loc[d] * 100, "+.1f"))
p(f"{day(d)}: weights add up to / long side / short side", f"{abs(w.loc[d].sum()):.3f} / {w.loc[d].clip(lower=0).sum():+.3f} / {w.loc[d].clip(upper=0).sum():+.3f}")
p(f"{day(n)}: returns (%)", three(nxt.loc[d], "+.2f"))
prod = w.loc[d] * nxt.loc[d]
p(f"weight x next return", three(prod, "+.3f"))
p(f"the alpha's return for {day(d)}, earned on {day(n)} (%)", f"{alpha[d]:+.3f} = {alpha[d]:+.2f}")
p(f"{day(n)}: mean return of the three (%)", f"{nxt.loc[d].mean():+.2f}")
# every step redoes from the digits the post shows
g3 = (score.loc[d] - round(mean, 3)).round(3)
assert (g3 == gap.round(3)).all() and round(g3.abs().sum(), 3) == round(gap.abs().sum(), 3)
assert ((g3 / round(g3.abs().sum(), 3)).round(3) == w.loc[d].round(3)).all()
p3 = (w.loc[d].round(3) * nxt.loc[d]).round(3)
assert (p3 == prod.round(3)).all() and round(p3.sum(), 3) == round(alpha[d], 3)
assert round((px.Tesla[d] / px.Tesla[b] - 1) * 100, 2) == ret.Tesla[d]
p(f"{day(d)}: score minus mean as shown, added up", f"{g3.sum():+.3f}")
p("if all three rose 2% on the next day: weights as shown x 2, added up", f"{abs((w.loc[d].round(3) * 2).sum()):.3f}")

# ------------------------------------------------------- the ten days ----
print("\n== the ten days: weights Tesla / Google / Costco, the alpha's return next day (%) ==")
for t in ten:
    p(f"{day(t)}", f"{three(w.loc[t], '+.3f')}   {alpha[t]:+.3f}")
p("ten days: the alpha's returns add up to (%)", f"{alpha[ten].sum():+.2f}")
p("ten days: days with a positive return", f"{(alpha[ten] > 0).sum()} of {len(ten)}")
assert round(alpha[ten].round(3).sum(), 2) == round(alpha[ten].sum(), 2)   # the column adds up as shown
p("ten days: pairs / information coefficient", f"{3 * len(ten)} / {ic(w.loc[ten], nxt.loc[ten]):+.2f}")
one = pd.Series({t: ic(w.loc[[t]], nxt.loc[[t]]) for t in w.index})
p(f"{day(d)} alone: correlation of its three pairs", f"{one[d]:+.2f}")
p("days of the year whose three pairs give a correlation above +0.5 or below -0.5", f"{(one.abs() > 0.5).sum()} of {len(one)}")

# ------------------------------------------------------------ the year ----
print("\n== the year ==")
p("first / last close", f"{px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("closes / returns / forecasts with a next day / pairs", f"{len(px)} / {len(ret)} / {len(w)} / {w.size}")
year_ic = ic(w, nxt)
p("year: information coefficient", f"{year_ic:+.3f}")
p("year: the alpha's returns add up to (%)", f"{alpha.sum():+.2f}")
p("year: days with a positive return", f"{(alpha > 0).sum()} of {len(alpha)}")
# The weights average zero, so the covariance of the pairs is the sum of weight x next return over (pairs - 1).
W, R = w.to_numpy().ravel(), nxt.to_numpy().ravel()
cov = np.cov(W, R)[0, 1]
p("year: mean weight", f"{abs(W.mean()):.3f}")
p("year: sum of weight x next return / (pairs - 1) = covariance", f"{alpha.sum():+.2f} / {W.size - 1} = {cov:+.4f}")
# a correlation is the covariance over two standard deviations, so it has the covariance's sign
assert abs(W.mean()) < 1e-12 and abs(cov - alpha.sum() / (W.size - 1)) < 1e-12 and abs(cov / (W.std(ddof=1) * R.std(ddof=1)) - year_ic) < 1e-12
assert round(round(alpha.sum(), 2) / (W.size - 1), 4) == round(cov, 4)
sw, sr = W.std(ddof=1), R.std(ddof=1)
p("year: standard deviation of the weights / of the next returns (%)", f"{sw:.4f} / {sr:.4f}")
p("year: covariance / (sd of weights x sd of returns) = coefficient", f"{cov:+.4f} / ({sw:.4f} x {sr:.4f}) = {cov / (sw * sr):+.4f}")
assert round(round(cov, 4) / (round(sw, 4) * round(sr, 4)), 3) == round(year_ic, 3)

# The coefficient of 26 October by hand, from the digits the post shows: weights to 3 decimals, returns to 2.
print(f"\n== {day(d)}: its three pairs worked by hand ==")
w3, r2 = w.loc[d].round(3), nxt.loc[d]
dev = (r2 - r2.mean()).round(2)
p(f"{day(n)}: mean return / deviations from it (%)", f"{r2.mean():+.2f} / {three(dev, '+.2f')}")
pr = (w3 * dev).round(3)
p("weight x deviation / added up", f"{three(pr, '+.3f')} / {pr.sum():+.3f}")
c3 = pr.sum() / 2
s_w, s_r = (w3 ** 2).sum() / 2, (dev ** 2).sum() / 2
p("covariance = sum / 2", f"{c3:+.4f}")
p("sum of weights squared / sum of deviations squared", f"{(w3 ** 2).sum():.4f} / {(dev ** 2).sum():.4f}")
p("standard deviation of the weights / of the returns", f"{s_w ** 0.5:.3f} / {s_r ** 0.5:.3f}")
p("coefficient = covariance / (product of the two)", f"{round(c3, 4) / (round(s_w ** 0.5, 3) * round(s_r ** 0.5, 3)):+.3f}")
assert round(pr.sum(), 3) == round((w3 * r2).sum(), 3)   # mean weight is zero: deviation or raw return gives the same sum
assert round(round(c3, 4) / (round(s_w ** 0.5, 3) * round(s_r ** 0.5, 3)), 2) == round(one[d], 2)

half = len(alpha) // 2
print("\n== the same test on parts of the year: days / pairs / information coefficient / sum of the alpha's returns (%) ==")
parts = {"the ten days": ten, "first half": alpha.index[:half], "second half": alpha.index[half:], "the year": alpha.index}
for name, idx in parts.items():
    p(f"{name}: {day(idx[0])} {idx[0].year} to {day(idx[-1])} {idx[-1].year}",
      f"{len(idx)} / {3 * len(idx)} / {ic(w.loc[idx], nxt.loc[idx]):+.3f} / {alpha[idx].sum():+.2f}")
assert round(round(alpha[:half].sum(), 2) + round(alpha[half:].sum(), 2), 2) == round(alpha.sum(), 2)
ic1, ic2 = round(ic(w[:half], nxt[:half]), 3), round(ic(w[half:], nxt[half:]), 3)
p("second half's coefficient minus the first half's", f"{ic2:+.3f} - ({ic1:+.3f}) = {ic2 - ic1:.3f}")
p("days on which one stock has a weight of +0.5 or -0.5", f"{(w.abs().max(axis=1).round(12) == 0.5).sum()} of {len(w)}")

# The opposite rule, score = plus today's return: every weight changes sign, so every result does.
flip = weights_from(ret).iloc[:-1]
assert np.allclose(flip, -w)
p("opposite rule (score = plus the return): return for 26 Oct / year's sum / year's coefficient",
  f"{(flip.loc[d] * nxt.loc[d]).sum():+.2f} / {(flip * nxt).sum(axis=1).sum():+.2f} / {ic(flip, nxt):+.3f}")

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(W, R, color=cs.GREY, s=14, alpha=0.7, zorder=2, label="one stock on one day")
slope = cov / W.var(ddof=1)
xs = np.array([-0.55, 0.55])
ax.plot(xs, R.mean() + slope * xs, color=cs.MAROON, lw=2, label=f"closest straight line (correlation {minus(f'{year_ic:+.3f}')})")
ax.scatter(w.loc[d], nxt.loc[d], color=cs.BLUE, s=60, zorder=4, label=f"the three pairs of {day(d)}")
offsets = {"Tesla": (22, 42), "Google": (8, 62), "Costco": (-8, -74)}
for name in NAMES.values():
    cs.note(ax, name, (w.loc[d, name], nxt.loc[d, name]), offsets[name], dot=False)
ax.set_xlim(-0.58, 0.58)
ax.set_ylim(R.min() - 1.5, R.max() + 1.5)
ax.set_xlabel("The stock's weight at the close of the day")
ax.set_ylabel("The stock's return on the next day (%)")
cs.title(ax, f"The {W.size} pairs of the year: each weight against the return that followed")
ax.legend()
cs.save(fig, OUT / "pairs.svg")
