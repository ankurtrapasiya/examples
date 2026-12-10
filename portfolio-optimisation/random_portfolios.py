# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Portfolio optimisation: choosing the weights".

Three companies: Apple (AAPL), Netflix (NFLX) and Morgan Stanley (MS). Prices: one year of closes,
adjusted for share splits and dividends, to 8 October 2026, the last trading day before the post's date, downloaded
once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next to this file, so
the numbers never move.

No optimiser here on purpose: the script scores seven portfolios whose weights are stated, and
draws random weights as dots to show the shape of what is possible. No code looks for best weights.
Run:  uv run examples/portfolio-optimisation/random_portfolios.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("portfolio-optimisation")
ROOT = 15.87                      # the square root of 252, as the Sharpe post rounds it
assert round(np.sqrt(252), 2) == ROOT


def p(label, value):
    print(f"{label:<74} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
px = px.rename(columns={"AAPL": "apple", "NFLX": "netflix", "MS": "ms"})
year = (px / px.shift(1) - 1).dropna() * 100
end = year.index.get_loc(pd.Timestamp("2025-11-12")) + 1
ten = year.iloc[end - 10:end].round(2)     # the post's ten days, returns as Table 2 shows them
later = year.iloc[end:]                    # every trading day after them, not rounded
day = lambda d: f"{d.day} {d:%b}"

# Yahoo's record of share splits in the year: closes before a split are divided by its ratio.
split = pd.read_csv(Path(__file__).with_name("splits.csv"), parse_dates=["date"]).iloc[0]
print(f"split: {split.ticker} {split.ratio:.0f} for 1 on {split.date:%d %B %Y}; the ten days end {ten.index[-1]:%d %B %Y}")
assert split.ticker == "NFLX" and split.ratio == 10 and split.date > ten.index[-1]

# The seven portfolios of the post: weights in Apple, Netflix and Morgan Stanley.
third = 1 / 3
PORTFOLIOS = {
    "All Apple": (1, 0, 0),
    "All Netflix": (0, 1, 0),
    "All Morgan Stanley": (0, 0, 1),
    "A third in each": (third, third, third),
    "60% Apple": (0.6, 0.2, 0.2),
    "60% Netflix": (0.2, 0.6, 0.2),
    "60% Morgan Stanley": (0.2, 0.2, 0.6),
}
assert all(abs(sum(w) - 1) < 1e-12 and min(w) >= 0 for w in PORTFOLIOS.values())


def score(returns, weights):
    """Mean and standard deviation of a portfolio's daily returns, and its Sharpe ratio per year
    with the risk-free rate at zero. The weights are put back at the start of every day."""
    daily = returns @ np.array(weights)
    return daily.mean(), daily.std(), np.sqrt(252) * daily.mean() / daily.std()


def table(returns):
    return pd.DataFrame({name: score(returns, w) for name, w in PORTFOLIOS.items()},
                        index=["mean", "sd", "sharpe"]).T


# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
start = px.index[px.index.get_loc(ten.index[0]) - 1]
p(f"{day(start)} {start.year}: closes Apple / Netflix / Morgan Stanley (the day before the ten)",
  f"{px.apple[start]:.2f} / {px.netflix[start]:.2f} / {px.ms[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: closes / returns", f"{px.apple[d]:.2f} {px.netflix[d]:.2f} {px.ms[d]:.2f} / {ten.apple[d]:+.2f} {ten.netflix[d]:+.2f} {ten.ms[d]:+.2f}")
p("sums of the ten returns, Apple / Netflix / Morgan Stanley", " / ".join(f"{v:.2f}" for v in ten.sum()))
mean10, sd10 = ten.mean(), ten.std()
p("means", " / ".join(f"{v:.3f}" for v in mean10))
p("standard deviations", " / ".join(f"{v:.3f}" for v in sd10))
runs = year.rolling(10).mean().dropna()     # every run of ten days in the year, the chosen one included
p("runs of ten days in the year with three positive means", f"{(runs > 0).all(axis=1).sum()} of {len(runs)}")

print("\n== 60% Apple, 20% Netflix, 20% Morgan Stanley ==")
w = np.array(PORTFOLIOS["60% Apple"])
parts = w * mean10.round(3).to_numpy()
p("mean: 0.6 x 0.151 + 0.2 x 0.516 + 0.2 x 0.420", f"{' + '.join(f'{v:.4f}' for v in parts)} = {parts.sum():.4f} ({parts.sum():.3f})")
mean_a, sd_a, _ = score(ten, w)
assert round(parts.sum(), 3) == round(mean_a, 3)

cov = ten.cov()
PAIRS = [("apple", "netflix"), ("apple", "ms"), ("netflix", "ms")]
for a, b in PAIRS:
    p(f"pair {a} and {b}: correlation", f"{ten[a].corr(ten[b]):+.2f}")
variance = w @ cov.to_numpy() @ w          # the six terms of the formula, added up
c = cov.to_numpy()
terms = [w[i] ** 2 * c[i, i] for i in range(3)] + [2 * w[i] * w[j] * c[i, j] for i, j in [(0, 1), (0, 2), (1, 2)]]
p("six terms: A, N, M, then pairs AN, AM, NM", f"{' + '.join(f'{t:.4f}' for t in terms)} = {sum(terms):.4f}")
assert abs(sum(terms) - variance) < 1e-12
p("variance of the portfolio / its square root", f"{variance:.3f} / {variance ** 0.5:.3f}")
p("standard deviation of the portfolio's ten daily returns, directly", f"{sd_a:.3f}")
assert round(variance ** 0.5, 3) == round(sd_a, 3)
assert abs(variance - sd_a ** 2) < 1e-12     # the formula is exact for sample numbers
average = (w * sd10.round(3).to_numpy()).sum()
p("weighted average of the three standard deviations", f"{' + '.join(f'{v:.3f}' for v in w * sd10.round(3).to_numpy())} = {average:.3f}")
# with every correlation at +1 each covariance is the product of the two standard deviations,
# and the six terms are the square of the weighted average
s_ = sd10.to_numpy()
assert abs(w @ np.outer(s_, s_) @ w - (w @ s_) ** 2) < 1e-12
p("every correlation at +1: variance = square of the weighted average", f"{average:.3f}^2 = {round(average, 3) ** 2:.3f}")
assert all(ten[a].corr(ten[b]) < 1 for a, b in PAIRS) and variance < round(average, 3) ** 2

print("\n== the seven portfolios on the ten days ==")
t10 = table(ten)
for name, row in t10.iterrows():
    from_shown = ROOT * round(row["mean"], 3) / round(row.sd, 3)
    p(f"{name}: mean / standard deviation / Sharpe ratio per year", f"{row['mean']:.3f} / {row.sd:.3f} / {row.sharpe:.2f}  (from the digits shown: {from_shown:.2f}, one decimal {row.sharpe:.1f})")
    assert round(from_shown, 1) == round(row.sharpe, 1)      # the post shows one decimal
# what the post says about these seven stated portfolios, checked (a comparison of seven rows, not a search)
assert (t10.sd["60% Apple"] <= t10.sd).all() and (t10.sharpe["60% Morgan Stanley"] >= t10.sharpe).all() and (t10["mean"]["All Netflix"] >= t10["mean"]).all()
assert t10.sd["60% Apple"] < sd10.min() and t10.sharpe["60% Morgan Stanley"] > t10.sharpe[:3].max()

# ------------------------------------------------------ random portfolios ----
print("\n== 5,000 portfolios with random weights ==")
N = 5_000
W = np.random.default_rng(9).dirichlet(np.ones(3), N)   # each row: three random weights
assert (W >= 0).all() and np.allclose(W.sum(axis=1), 1)  # none negative, each row adds up to 1


def cloud(returns):
    mean = W @ returns.mean().to_numpy()
    sd = np.sqrt(np.einsum("ij,jk,ik->i", W, returns.cov().to_numpy(), W))
    return mean, sd


m10, s10 = cloud(ten)
p("random portfolios with less risk than 60% Apple", f"{(s10 < t10.sd['60% Apple']).sum()} of {N}")
p("random portfolios with more mean return and less risk than All Morgan Stanley", f"{((m10 > mean10.ms) & (s10 < sd10.ms)).sum()} of {N}")
p("random portfolios with a higher Sharpe ratio than each of the seven", f"{(m10 / s10 > (t10['mean'] / t10.sd).max()).sum()} of {N}")

# -------------------------------------------------------- the later days ----
print("\n== the same seven portfolios on the days after ==")
p("first / last day / number of days", f"{later.index[0]:%d %B %Y} / {later.index[-1]:%d %B %Y} / {len(later)}")
tl = table(later)
for name, row in tl.iterrows():
    p(f"{name}: mean / standard deviation / Sharpe ratio per year", f"{row['mean']:+.3f} / {row.sd:.3f} / {row.sharpe:+.2f}")
rank10, rankl = t10.sharpe.rank(ascending=False).astype(int), tl.sharpe.rank(ascending=False).astype(int)
for name in PORTFOLIOS:
    p(f"{name}: place by Sharpe ratio, ten days -> later days", f"{rank10[name]} -> {rankl[name]}")
mrank10, mrankl = t10["mean"].rank(ascending=False).astype(int), tl["mean"].rank(ascending=False).astype(int)
p("All Netflix: place by mean return of the seven, ten days -> later days", f"{mrank10['All Netflix']} -> {mrankl['All Netflix']}")
assert (tl.sd["A third in each"] <= tl.sd).all() and (tl.sd < tl.sd["60% Apple"]).sum() == 1   # lowest and second lowest risk of the seven
assert list(mean10.sort_values().index) == ["apple", "ms", "netflix"] == list(later.mean().sort_values().index)[::-1]   # the order of the means reversed
assert list(sd10.sort_values().index) == ["apple", "ms", "netflix"] == list(later.std().sort_values().index)             # the order of the risks did not
assert (later.std() > sd10).all() and (later.mean() < 0).sum() == 1 and later.mean().netflix < 0
assert rankl["60% Morgan Stanley"] == 4 and (tl.sharpe > 0).sum() == 4 and (tl.sharpe["All Apple"] >= tl.sharpe).all() and (t10.sharpe["All Apple"] <= t10.sharpe).all()
assert (tl.sd > t10.sd).all()   # every risk is higher on the later days
three = list(PORTFOLIOS)[3:]
p("portfolios of three companies with less risk than Apple alone, ten days / later days", f"{(t10.sd[three] < t10.sd['All Apple']).sum()} of 4 / {(tl.sd[three] < tl.sd['All Apple']).sum()} of 4")

# ------------------------------------------------------------------ charts ----
SHORT = {"All Apple": "all Apple", "All Netflix": "all Netflix", "All Morgan Stanley": "all Morgan Stanley"}


def draw(ax, mean, sd, tab, offsets):
    """The random portfolios as small dots and the seven of the post as labelled ones."""
    ax.scatter(sd, mean, s=5, color=cs.GREY, alpha=0.45, rasterized=True, label="a portfolio with random weights")
    one, three = list(PORTFOLIOS)[:3], list(PORTFOLIOS)[3:]
    ax.scatter(tab.sd[one], tab["mean"][one], s=46, marker="s", color=cs.BLUE, zorder=4, label="all the money in one company")
    ax.scatter(tab.sd[three], tab["mean"][three], s=46, color=cs.MAROON, zorder=4, label="a portfolio of the three companies with stated weights")
    for name, offset in offsets.items():
        cs.note(ax, SHORT.get(name, name[0].lower() + name[1:]), (tab.sd[name], tab["mean"][name]), offset, dot=False)
    ax.set_xlabel("Risk: the standard deviation of the daily returns (%)")
    ax.set_ylabel("Mean daily return (%)")


cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
draw(ax, m10, s10, t10, {
    "All Apple": (12, -12), "All Netflix": (-10, 16), "All Morgan Stanley": (22, -18), "A third in each": (-30, 14),
    "60% Apple": (-16, -4), "60% Netflix": (-8, 46), "60% Morgan Stanley": (-22, 30),
})
through = "60% Morgan Stanley"                   # stated in the post and asserted above, not searched for
slope = t10["mean"][through] / t10.sd[through]
xs = np.array([0, 1.5])
ax.plot(xs, slope * xs, color=cs.MAROON, lw=1.3, ls="--", label="line from zero through 60% Morgan Stanley")
ax.set_xlim(0, 1.5)
ax.set_ylim(0, 0.75)
cs.title(ax, f"Ten days to {ten.index[-1].day} {ten.index[-1]:%B %Y}: risk and mean return of {N:,} random portfolios")
ax.legend()
cs.save(fig, OUT / "ten-days.svg")

assert 0 < s10.min() and s10.max() < 1.5 and 0 < m10.min() and m10.max() < 0.75   # every dot is inside the axes
