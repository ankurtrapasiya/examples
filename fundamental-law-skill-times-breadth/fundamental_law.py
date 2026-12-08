# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "The fundamental law: skill times the root of independent bets".

Part 1 is arithmetic on a made-up coin that lands your way 55 times in 100: one bet, the same
$400 split into more and more bets, the law next to the exact ratio, and how many independent
bets two or three bets count as when their results move together. Nothing is drawn at random.
Part 2 counts how many independent bets the blog's five tickers were, 2020 to October 2025.
Run:  uv run examples/fundamental-law-skill-times-breadth/fundamental_law.py
"""
import sys
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("fundamental-law-skill-times-breadth")
P_RIGHT, STAKE = 0.55, 400.0
SPLITS = (1, 4, 16, 100, 400)


def p(label, value):
    print(f"{label:<66} {value}")


def one_bet(p_right, size=1.0):
    """Expected profit and standard deviation of one even-money bet: +size or -size."""
    mean = size * (p_right - (1 - p_right))
    return mean, sqrt(size**2 - mean**2)            # E[x^2] - mean^2, and x^2 is always size^2


def split(n, p_right=P_RIGHT, stake=STAKE):
    """The stake in n equal independent bets: means add, variances add."""
    mean, sd = one_bet(p_right, stake / n)
    return n * mean, sqrt(n) * sd


def count(corr):
    """How many independent bets n equal-risk bets count as: n squared over the variance of
    their sum, and that variance is the sum of every entry of their correlation table."""
    corr = np.asarray(corr)
    return len(corr) ** 2 / corr.sum()


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: one $1 bet on a coin that lands your way 55 times in 100 ==")
m1, s1 = one_bet(P_RIGHT)
p("expected profit, 0.55 x 1 + 0.45 x (-1)", f"${m1:.2f}")
p("variance 1 - 0.10^2 / standard deviation", f"{s1**2:.4f} / ${s1:.4f}")
p("ratio of one bet, expected profit / standard deviation", f"{m1 / s1:.4f}")
p("information coefficient, 2 x 0.55 - 1", f"{2 * P_RIGHT - 1:.2f}")

print("\n== made-up: share of forecasts right -> information coefficient -> ratio of one bet ==")
for share in (0.50, 0.52, 0.55, 0.60, 0.75):
    ic = 2 * share - 1
    m, s = one_bet(share)
    p(f"right {share:.0%}: IC = 2 x {share:.2f} - 1 / ratio of one bet / ratio above IC", f"{ic:.2f} / {m / s:.4f} / {(m / s / ic - 1 if ic else 0):.1%}")

print(f"\n== made-up: ${STAKE:.0f} split into equal bets on the 55% coin ==")
for n in SPLITS:
    mean, sd = split(n)
    p(f"{n:>3} bets of ${STAKE / n:,.0f}: expected / std / ratio / law 0.10 x sqrt(n)", f"${mean:.2f} / ${sd:.2f} / {mean / sd:.4f} / {(2 * P_RIGHT - 1) * sqrt(n):.2f}")
p("400 bets of $1: variance 400 x 0.99 / its square root", f"{400 * s1**2:.2f} / ${sqrt(400 * s1**2):.2f}")
p("one $400 bet: ratio, the same as for a $1 bet", f"{split(1)[0] / split(1)[1]:.4f}")
p("ratio of 400 bets over ratio of 1 bet = sqrt(400)", f"{split(400)[0] / split(400)[1] / (m1 / s1):.1f}")

print("\n== made-up: three forecasters, the law ==")
FORECASTERS = (("A", 0.10, 100), ("B", 0.04, 625), ("C", 0.20, 25))
for name, ic, br in FORECASTERS:
    p(f"{name}: right {(1 + ic) / 2:.0%}, IC {ic:.2f}, {br} bets a year: IC x sqrt(bets)", f"{ic:.2f} x {sqrt(br):.0f} = {ic * sqrt(br):.2f}")
p("A with 200 bets (double breadth) / 400 bets (four times)", f"{0.10 * sqrt(200):.3f} / {0.10 * sqrt(400):.2f}")
p("A with IC 0.20 (double skill) at 100 bets", f"{0.20 * sqrt(100):.2f}")
p("sqrt(2) / sqrt(4)", f"{sqrt(2):.3f} / {sqrt(4):.0f}")

print("\n== made-up: two equal bets whose results have correlation rho ==")
for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
    k = count([[1, rho], [rho, 1]])
    p(f"rho {rho:.2f}: std of the sum sqrt(2 + 2 rho) / count 2 / (1 + rho) / ratio", f"{sqrt(2 + 2 * rho):.3f} / {k:.2f} / {m1 / s1 * sqrt(k):.4f}")

print("\n== made-up: three bets, AAPL, MSFT, COST ==")
toy = pd.DataFrame([[1, 0.8, 0.2], [0.8, 1, 0.2], [0.2, 0.2, 1]], index=["AAPL", "MSFT", "COST"], columns=["AAPL", "MSFT", "COST"])
p("sum of every entry of the table, 3 + 2 x (0.8 + 0.2 + 0.2)", f"{toy.values.sum():.1f}")
p("three bets count as 9 / 5.4", f"{count(toy):.2f}")
p("AAPL and MSFT alone, 4 / 3.6 / AAPL and COST alone, 4 / 2.4", f"{count(toy.loc[['AAPL', 'MSFT'], ['AAPL', 'MSFT']]):.2f} / {count(toy.loc[['AAPL', 'COST'], ['AAPL', 'COST']]):.2f}")
ones = np.ones((50, 50))                            # 50 bets whose results move together completely
p("50 bets, every correlation 1: sum of the table / count 2500 / that", f"{ones.sum():,.0f} / {count(ones):.2f}")

print("\n== made-up: two groups of bets with different skill; costs and limits ==")
ir2 = 100 * 0.10**2 + 300 * 0.02**2
p("100 bets at IC 0.10 plus 300 at IC 0.02: IR squared = 1.00 + 0.12", f"{ir2:.2f}")
p("its square root / all 400 bets at IC 0.10", f"{sqrt(ir2):.3f} / {0.10 * sqrt(400):.2f}")
p("transfer coefficient 0.75 on an information ratio of 1.00", f"{1.00 * 0.75:.2f}")

# ------------------------------------------------------- part 2: real data ----
print("\n== five tickers: one equal-risk bet on each, every day ==")
r = md.daily_returns(md.prices())
tickers = list(r.columns)
n = len(tickers)
p("first / last day of returns / trading days", f"{r.index[0]:%d %B %Y} / {r.index[-1]:%d %B %Y} / {len(r)}")
ratio = r.mean() / r.std()
for t in tickers:
    p(f"{t}: average daily return / standard deviation / ratio of one bet", f"{r[t].mean():.3%} / {r[t].std():.2%} / {ratio[t]:.4f}")
p("average ratio of one bet", f"{ratio.mean():.4f}")

corr = r.corr()
print(corr.round(2).to_string())
pairs = corr.values[np.triu_indices(n, k=1)]
p("sum of the 10 pairs: 2 decimals / unrounded", f"{pairs.round(2).sum():.2f} / {pairs.sum():.4f}")
p("average pair", f"{pairs.mean():.3f}")
z = r / r.std()                                     # each bet scaled to a standard deviation of 1
total = z.sum(axis=1)
p("std of the sum of five bets: if independent sqrt(5) / measured", f"{sqrt(n):.3f} / {total.std():.3f}")
p("variance of the sum, 5 + 2 x sum of pairs / its square root", f"{corr.values.sum():.4f} / {sqrt(corr.values.sum()):.3f}")
p("five bets count as 25 / variance of the sum", f"{count(corr):.2f}")

print("\n== add the tickers one at a time ==")
order = ["SPY", "NVDA", "GS", "XOM", "GLD"]
built = [count(corr.loc[order[:k], order[:k]]) for k in range(1, n + 1)]
for k, v in enumerate(built, 1):
    p(f"{' + '.join(order[:k])}", f"{k} positions count as {v:.2f}")
no_spy = [t for t in tickers if t != "SPY"]
p("NVDA, GS, XOM, GLD without SPY", f"4 positions count as {count(corr.loc[no_spy, no_spy]):.2f}")
p("sum of every entry of the table: without SPY / with SPY", f"{corr.loc[no_spy, no_spy].values.sum():.2f} / {corr.values.sum():.2f}")
for t in no_spy:
    p(f"SPY with {t}: correlation / the pair counts as", f"{corr.loc['SPY', t]:.2f} / {count(corr.loc[['SPY', t], ['SPY', t]]):.2f}")

print("\n== year by year ==")
for y, d in r.groupby(r.index.year):
    c = d.corr()
    p(f"{y}: trading days / average pair / five bets count as", f"{len(d)} / {c.values[np.triu_indices(n, k=1)].mean():.2f} / {count(c):.2f}")

print("\n== take the market's part out of NVDA, GS, XOM, GLD ==")
spy = r["SPY"]
beta = {t: r[t].cov(spy) / spy.var() for t in no_spy}
left = pd.DataFrame({t: r[t] - beta[t] * spy for t in no_spy})      # what is left after beta x SPY
p("betas to SPY", " / ".join(f"{t} {b:.2f}" for t, b in beta.items()))
print(left.corr().round(2).to_string())
lp = left.corr().values[np.triu_indices(4, k=1)]
p("sum of the 6 pairs: 2 decimals / unrounded", f"{lp.round(2).sum():.2f} / {lp.sum():.4f}")
p("four bets on the returns count as", f"{count(corr.loc[no_spy, no_spy]):.2f}")
p("four bets on what is left: 4 + 2 x sum of pairs / count 16 / that", f"{left.corr().values.sum():.3f} / {count(left.corr()):.2f}")

print("\n== a year of daily bets: the ratio with each count ==")
p("bets a year at face value, 5 x 252", f"{n * 252}")
p("independent bets a year, count x 252", f"{count(corr) * 252:.0f}")
p("average ratio of one bet x sqrt(1260)", f"{ratio.mean() * sqrt(n * 252):.2f}")
p("average ratio of one bet x sqrt(count x 252)", f"{ratio.mean() * sqrt(count(corr) * 252):.2f}")
p("measured: daily ratio of the five bets together / x sqrt(252)", f"{total.mean() / total.std():.4f} / {total.mean() / total.std() * sqrt(252):.2f}")
p("face-value ratio over measured ratio, sqrt(5 / count)", f"{sqrt(n / count(corr)):.2f}")

# self-check: the count from the correlation table is the count from the measured variance
assert abs(count(corr) - n**2 / total.var()) < 1e-9
assert abs(ratio.mean() * sqrt(count(corr) * 252) - total.mean() / total.std() * sqrt(252)) < 1e-9

# ----------------------------------------------------------------- charts ----
cs.apply()

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "The same $400 in more and more bets on a 55% coin")
ns = np.array(SPLITS)
means, sds = zip(*(split(k) for k in ns))
ax.plot(ns, sds, color=cs.MAROON, marker="o", label="standard deviation of the total profit")
ax.plot(ns, means, color=cs.BLUE, marker="o", label="expected total profit")
ax.set_xscale("log")
cs.note(ax, f"1 bet: ${sds[0]:.2f}", (ns[0], sds[0]), (16, -4))
cs.note(ax, f"400 bets: ${sds[-1]:.2f}", (ns[-1], sds[-1]), (-12, -22))
cs.note(ax, f"always ${means[0]:.0f}", (ns[1], means[1]), (0, -22))
ax.set_ylim(-40, None)
ax.set_xticks(ns)
ax.set_xticklabels([str(k) for k in ns])
ax.set_xlabel("Number of equal bets the $400 is split into")
ax.set_ylabel("Dollars (expected total profit and its standard deviation)")
ax.legend()
cs.save(fig, OUT / "coin-split.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "The information ratio the law gives, by skill and breadth")
br = np.arange(1, 701)
for (name, ic, bets), colour in zip((FORECASTERS[2], FORECASTERS[0], FORECASTERS[1]), (cs.MAROON, cs.BLUE, cs.GREY)):
    ax.plot(br, ic * np.sqrt(br), color=colour, label=f"forecaster {name}: skill (information coefficient) {ic:.2f}")
for (name, ic, bets), off in zip(FORECASTERS, ((0, 18), (0, 18), (0, 18))):
    cs.note(ax, name, (bets, ic * sqrt(bets)), off)
ax.axhline(1, color=cs.GREY, lw=0.8, ls="--")
ax.set_xlim(-15, 700)
ax.set_ylim(0, 5.5)                                 # holds the top curve: 0.20 x sqrt(700) = 5.29
ax.set_xlabel("Breadth (independent bets a year)")
ax.set_ylabel("Information ratio the law gives")
ax.legend()
cs.save(fig, OUT / "skill-breadth.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Positions held and the independent bets they count as, 2020 to 2025")
ks = np.arange(1, n + 1)
ax.plot(ks, built, color=cs.MAROON, marker="o", label="independent bets the positions count as")
ax.plot(ks, ks, color=cs.GREY, marker="o", label="positions held")
cs.note(ax, f"{built[1]:.2f}", (2, built[1]), (0, -20))
cs.note(ax, f"{built[3]:.2f}", (4, built[3]), (0, -20))
cs.note(ax, f"{built[-1]:.2f}", (n, built[-1]), (-14, -16))
ax.set_xticks(ks)
ax.set_xticklabels([order[0]] + [f"+ {t}" for t in order[1:]])
ax.set_ylim(0, None)
ax.set_xlabel("Tickers held, added one at a time")
ax.set_ylabel("Number of positions and of independent bets")
ax.legend()
cs.save(fig, OUT / "positions-and-bets.svg")
