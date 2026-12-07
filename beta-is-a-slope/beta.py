# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Beta and alpha: how much of the market you carry, and what is left".

Part 1 uses five made-up days for three well-known names, so every number can be redone by hand.
Part 2 regresses each ticker's daily return on SPY's: beta, alpha, CAPM's required return, a
one-year rolling beta, and a long NVDA position hedged by dollars or by beta.
Blog data: SPY, NVDA, GS, XOM, GLD, 2020-2025.  Run:  uv run examples/beta-is-a-slope/beta.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("beta-is-a-slope")
RF = 0.02


def p(label, value):
    print(f"{label:<64} {value}")


def line(y, x):
    """Slope, intercept and leftovers of the least-squares line of y on x."""
    beta = y.cov(x) / x.var()
    alpha = y.mean() - beta * x.mean()
    return beta, alpha, y - (alpha + beta * x)


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: five days, returns in percent ==")
toy = pd.DataFrame({
    "market": [2.0, -1.0, 1.0, -2.0, 0.0],
    "TSLA": [4.6, -2.9, 1.1, -3.4, 1.1],
    "KO": [1.2, -0.1, 0.9, -0.8, -1.2],
    "PFE": [3.4, -4.2, -3.8, 2.6, 2.0],
}, index=[1, 2, 3, 4, 5])
tm = toy["market"]
toy_rows = {}
for t in ["TSLA", "KO", "PFE"]:
    beta, alpha, left = line(toy[t], tm)
    rho, ratio = toy[t].corr(tm), toy[t].std() / tm.std()
    toy_rows[t] = (beta, alpha)
    p(f"{t}: beta / alpha", f"{beta:.2f} / {alpha:.2f}")
    p(f"{t}: correlation x volatility ratio = beta", f"{rho:.3f} x {ratio:.3f} = {rho * ratio:.2f}")
    p(f"{t}: volatility / R squared (= correlation squared)", f"{toy[t].std():.2f} / {1 - left.var() / toy[t].var():.2f} ({rho ** 2:.2f})")
p("market: volatility", f"{tm.std():.2f}")
beta, alpha, left = line(toy["TSLA"], tm)
for d in toy.index:
    p(f"TSLA day {d}: alpha + beta x market + leftover = return", f"{alpha:.1f} + {beta * tm[d]:+.1f} + {left[d]:+.1f} = {toy['TSLA'][d]:+.1f}")
p("TSLA: the five leftovers add up to", f"{abs(left.sum()):.1f}")
half = 0.5 * toy["TSLA"] + 0.5 * toy["KO"]
p("half TSLA, half KO: beta of the mix / weighted average", f"{line(half, tm)[0]:.2f} / {0.5 * toy_rows['TSLA'][0] + 0.5 * toy_rows['KO'][0]:.2f}")

print("\n== made-up: required return and alpha, percent a year ==")
toy_rf, toy_rm = 3.0, 8.0
for t, actual in [("TSLA", 13.0), ("KO", 7.0), ("PFE", 9.0)]:
    required = toy_rf + toy_rows[t][0] * (toy_rm - toy_rf)
    p(f"{t}: required {toy_rf:.0f} + beta x {toy_rm - toy_rf:.0f} / actual / alpha", f"{required:.1f} / {actual:.1f} / {actual - required:+.1f}")
p("alpha 1.5 with standard error 1.0: t", f"{1.5 / 1.0:.1f}")
p("risk-free rate of 3% a year, per trading day (3 / 252)", f"{toy_rf / 252:.3f}%")

print("\n== made-up: $100 of TSLA hedged with the market fund ==")
for short in [100, 200]:
    pnl = toy["TSLA"] - short / 100 * tm                      # dollars a day on $100 of TSLA
    p(f"short ${short}: beta-dollars left / dollars made on each of the five days", f"{100 * toy_rows['TSLA'][0] - short:+.0f} / {' '.join(f'{v:+.1f}' for v in pnl)}")

# ------------------------------------------------------- part 2: real data ----
px = md.prices()
r = md.daily_returns(px)
m = r["SPY"]
p("first / last day of returns", f"{r.index[0]:%d %B %Y} / {r.index[-1]:%d %B %Y}")

print("\n== beta and alpha, daily regression on SPY, 2020-2025 ==")
rows = {}
for t in ["NVDA", "GS", "XOM", "GLD"]:
    y = r[t]
    beta, alpha_d, resid = line(y, m)
    rho = y.corr(m)
    r2 = 1 - resid.var() / y.var()
    sxx = ((m - m.mean()) ** 2).sum()
    s2 = resid.var(ddof=2)
    se = np.sqrt(s2 / sxx)                                          # standard error of the slope
    se_alpha = np.sqrt(s2 * (1 / len(m) + m.mean() ** 2 / sxx))     # and of the intercept
    rows[t] = dict(beta=beta, alpha=alpha_d * 252, rho=rho, r2=r2, sig=y.std() * np.sqrt(252), se=se)
    p(f"{t}: beta / rho x sigma_i/sigma_m", f"{beta:.2f} / {rho:.3f} x {y.std() / m.std():.3f} = {rho * y.std() / m.std():.2f}")
    p(f"{t}: alpha (daily x 252) / R^2 / beta standard error", f"{alpha_d * 252:+.1%} / {r2:.2f} / {se:.3f}")
    p(f"{t}: alpha standard error (x 252) / t", f"{se_alpha * 252:.1%} / {alpha_d / se_alpha:.2f}")
p("SPY sigma (annual)", f"{m.std() * np.sqrt(252):.1%}")
p("trading days", f"{len(m)}")

print("\n== CAPM: required return vs what happened ==")
rm = (1 + m).prod() ** (252 / len(m)) - 1
p("market (SPY) compound annual return", f"{rm:.2%}")
p("market return above the risk-free rate, percentage points", f"{100 * (rm - RF):.2f}")
for t, d in rows.items():
    actual = (1 + r[t]).prod() ** (252 / len(r)) - 1
    required = RF + d["beta"] * (rm - RF)
    p(f"{t}: beta (3 decimals) / required Rf + beta(Rm - Rf) / actual / Jensen's alpha", f"{d['beta']:.3f} / {required:.1%} / {actual:.1%} / {actual - required:+.1%}")

print("\n== rolling one-year beta ==")
roll = {t: r[t].rolling(252).cov(m) / m.rolling(252).var() for t in ["NVDA", "GS", "XOM", "GLD"]}
for t, s in roll.items():
    p(f"{t}: rolling 252-day beta, min / max", f"{s.min():.2f} / {s.max():.2f}")
# a one-year window has fewer days than the full sample, so its beta is less precise
y, n = r["NVDA"], 252
ses = []
for i in range(n, len(y) + 1):
    yw, mw = y.iloc[i - n:i], m.iloc[i - n:i]
    bw = yw.cov(mw) / mw.var()
    res = yw - (yw.mean() - bw * mw.mean() + bw * mw)
    ses.append(np.sqrt(res.var(ddof=2) / ((mw - mw.mean()) ** 2).sum()))
p("NVDA: standard error of a 252-day beta, min / max", f"{min(ses):.2f} / {max(ses):.2f}")
span = roll["NVDA"].max() - roll["NVDA"].min()
p("NVDA: range of the rolling beta / range over the largest standard error", f"{span:.2f} / {span / max(ses):.1f}")

print("\n== hedging a long NVDA book against SPY, 2024 ==")
tr, te = r.loc[:"2023"], r.loc["2024"]
b_a = tr["NVDA"].cov(tr["SPY"]) / tr["SPY"].var()
p("NVDA beta estimated on 2020-2023", f"{b_a:.2f}")
long_only = te["NVDA"]
dollar = te["NVDA"] - te["SPY"]
beta_n = te["NVDA"] - b_a * te["SPY"]
for name, s in [("long NVDA only", long_only), ("dollar-neutral hedge: short $1 SPY per $1 NVDA", dollar), (f"hedge sized by beta: short ${b_a:.2f} SPY per $1 NVDA", beta_n)]:
    p(f"2024 {name}: sum of daily P&L / daily sigma / beta to SPY", f"{s.sum():+.1%} / {s.std():.2%} / {s.cov(te['SPY']) / te['SPY'].var():+.2f}")
p("2024 SPY: sum of daily returns / compound return", f"{te['SPY'].sum():+.1%} / {(1 + te['SPY']).prod() - 1:+.1%}")
p("2024 cost of each hedge, points: dollar neutral / sized by beta", f"{100 * te['SPY'].sum():.1f} / {100 * b_a * te['SPY'].sum():.1f}")
b_24 = te["NVDA"].cov(te["SPY"]) / te["SPY"].var()
p("share of 2024's beta the old hedge cancelled", f"{b_a / b_24:.2f}")

# ----------------------------------------------------------------- charts ----
cs.apply()

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Five made-up days: each stock's return against the market's")
xs = np.linspace(-2.3, 2.3, 20)
for t, col in zip(["TSLA", "KO", "PFE"], [cs.MAROON, cs.BLUE, cs.AMBER]):
    b, a = toy_rows[t]
    ax.scatter(tm, toy[t], s=34, color=col, label=f"{t}, one day")
    ax.plot(xs, a + b * xs, color=col, label=f"{t} fitted line, slope {b:.1f}")
ax.axhline(0, color=cs.GREY, lw=0.8)
ax.axvline(0, color=cs.GREY, lw=0.8)
ax.set_xlabel("Market's return that day (%)")
ax.set_ylabel("Stock's return that day (%)")
ax.legend()
cs.save(fig, OUT / "five-days.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "NVDA's daily return against SPY's, 2020 to 2025")
ax.scatter(100 * m, 100 * r["NVDA"], s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one trading day")
xs = np.linspace(m.min(), m.max(), 50)
d = rows["NVDA"]
ax.plot(100 * xs, 100 * (d["alpha"] / 252 + d["beta"] * xs), color=cs.MAROON, label=f"fitted line, slope {d['beta']:.2f}")
ax.plot(100 * xs, 100 * xs, color=cs.BLUE, lw=1, ls="--", label="slope 1: a stock that moves exactly as the market does")
ax.set_xlabel("SPY daily return (%)")
ax.set_ylabel("NVDA daily return (%)")
ax.legend()
cs.save(fig, OUT / "cloud.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Beta measured on a one-year window that slides forward")
for t, col in zip(["NVDA", "GS", "XOM", "GLD"], [cs.MAROON, cs.BLUE, cs.AMBER, cs.GREEN]):
    ax.plot(roll[t].index, roll[t], color=col, label=f"{t}")
s = roll["NVDA"]
cs.note(ax, f"NVDA {s.max():.2f}", (s.idxmax(), s.max()), (20, -6))
cs.note(ax, f"NVDA {s.min():.2f}", (s.idxmin(), s.min()), (14, 44))
s = roll["GLD"]
cs.note(ax, f"GLD {s.min():.2f}".replace("-", "−"), (s.idxmin(), s.min()), (20, -14))
ax.set_ylim(-0.6, None)
ax.axhline(1, color=cs.GREY, lw=1, ls="--", label="beta 1: the market itself")
ax.set_xlabel("Date (end of the one-year window)")
ax.set_ylabel("Beta to SPY")
ax.legend()
cs.save(fig, OUT / "rolling.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "2024: long NVDA with no hedge, a dollar-neutral hedge and a hedge sized by beta")
for name, s, col in [("long NVDA, no hedge", long_only, cs.GREY), ("short 1 dollar of SPY per dollar of NVDA", dollar, cs.BLUE),
                     (f"short {b_a:.2f} dollars of SPY per dollar of NVDA", beta_n, cs.MAROON)]:
    ax.plot(s.index, 100 * s.cumsum(), color=col, label=name)
    cs.note(ax, f"{s.sum():+.1%}", (s.index[-1], 100 * s.sum()), (10, 0))
ax.axhline(0, color=cs.GREY, lw=0.8)
ax.set_xlabel("Date")
ax.set_ylabel("Profit so far (% of the NVDA position)")
ax.legend()
cs.save(fig, OUT / "hedge.svg")
