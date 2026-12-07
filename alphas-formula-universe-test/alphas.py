# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scipy"]
# ///
"""Numbers and charts for the alphas post.

Part 1 (the concept) uses made-up numbers only: a five-stock scaling example, a simulated signal
whose strength is built in, the decay and combining formulas. Part 2 (the worked example) takes one
formula, Alpha#10 of Kakushadze's "101 Formulaic Alphas" (Appendix A), through the five tickers.
Run:  uv run examples/alphas-formula-universe-test/alphas.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("alphas-formula-universe-test")
rng = np.random.default_rng(7)


def row_ic(score, ret):
    """Rank correlation of score with return, one value per row (per day): rank both, then the
    ordinary correlation of the ranks."""
    a = rankdata(score, axis=1)
    b = rankdata(ret, axis=1)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))


# ---------------------------------------------------------------- Part 1: putting scores on one scale
print("PART 1")
print("Five raw scores on a made-up day, put on one scale")
raw = pd.Series([-2.0, 1.0, 3.0, 4.0, 40.0], index=["AAPL", "JPM", "COST", "MSFT", "TSLA"])   # real names, made-up scores
wins = raw.clip(raw.sort_values().iloc[1], raw.sort_values().iloc[-2])   # winsorise: pull the two ends in to their neighbours
scale = pd.DataFrame({
    "raw": raw,
    "rank": raw.rank(pct=True),                                          # 0.2 .. 1.0
    "z-score": (raw - raw.mean()) / raw.std(ddof=0),
    "winsorised": wins,
    "z of winsorised": (wins - wins.mean()) / wins.std(ddof=0),
    "minus the mean": wins - wins.mean(),                                # neutralised: sums to zero
})
print(scale.round(2).to_string())
print(f"mean raw {raw.mean():.1f}, sd raw {raw.std(ddof=0):.2f}; mean winsorised {wins.mean():.1f}, "
      f"sd winsorised {wins.std(ddof=0):.2f}; sum of 'minus the mean' {(wins - wins.mean()).sum():.1f}")

# ---------------------------------------------------------------- Part 1: one toy day, three stocks
print()
print("Three stocks, one made-up day: the coefficient by hand")
toy = pd.DataFrame({"yesterday ($)": [200.0, 100.0, 1000.0], "today ($)": [204.0, 99.0, 970.0],          # round, made-up prices
                    "next day (%)": [-0.5, 1.0, 0.2]}, index=["AAPL", "JPM", "COST"])
toy["move today (%)"] = (toy["today ($)"] / toy["yesterday ($)"] - 1) * 100
toy["score"] = -toy["move today (%)"]
toy["rank of score"] = toy["score"].rank()
toy["rank of next day"] = toy["next day (%)"].rank()
print(toy.to_string())
print(f"coefficient that day: {row_ic(toy[['score']].T.values, toy[['next day (%)']].T.values)[0]:.2f}")

# ---------------------------------------------------------------- Part 1: a signal with a known strength
print()
print("A simulated signal with the strength built in")
TRUE_IC, DAYS = 0.05, 250


def simulate(n):
    """score and next-day return for n stocks over DAYS days, correlated by TRUE_IC by construction"""
    s = rng.standard_normal((DAYS, n))
    r = TRUE_IC * s + np.sqrt(1 - TRUE_IC ** 2) * rng.standard_normal((DAYS, n))
    return s, r


sim = {}
for n in (500, 5):
    s, r = simulate(n)
    real = row_ic(s, r)
    luck = row_ic(rng.permuted(s, axis=1), r)                            # same scores, dealt to the wrong stocks
    sim[n] = (real, luck)
    print(f"{n:>3} stocks: built-in signal  mean {real.mean():+.3f}  day-to-day sd {real.std():.3f}  days above 0: {100 * (real > 0).mean():.0f}%")
    print(f"{n:>3} stocks: shuffled scores  mean {luck.mean():+.3f}  day-to-day sd {luck.std():.3f}  days above 0: {100 * (luck > 0).mean():.0f}%")

# ---------------------------------------------------------------- Part 1: decay and combining, from the formulas
print()
print("Decay: IC(j) = IC(1) * g^(j-1), half-life 3 days, IC(1) = 0.08")
g = 0.5 ** (1 / 3)
print(f"g = {g:.3f}; a holding period of 0.6 days is a turnover of {100 / 0.6:.0f}% a day")
print("  ".join(f"day {j}: {0.08 * g ** (j - 1):.3f}" for j in (1, 2, 3, 4, 7, 10)))
print("Combining two equal signals: IC(com) = IC * sqrt(2 / (1 + corr)), IC = 0.05")
print("  ".join(f"corr {c}: {0.05 * np.sqrt(2 / (1 + c)):.4f}" for c in (0, 0.5, 0.9, 1)))

# ---------------------------------------------------------------- Part 2: one alpha on the five tickers
print()
print("PART 2")
SHOW_DAY = pd.Timestamp("2024-01-10")
HORIZONS = [1, 2, 3, 5, 10, 20]
px = md.prices()
d1 = px.diff()                                                           # today's close minus yesterday's


def raw_signal(window):
    """keep today's move if the close moved the same way every day of the window, else flip its sign"""
    lo, hi = d1.rolling(window).min(), d1.rolling(window).max()
    return d1.where(lo > 0, d1.where(hi < 0, -d1)).where(lo.notna())   # no score until the window is full


alpha = raw_signal(4).rank(axis=1, pct=True).dropna()                    # Alpha#10: ranked across the five, 0.2 .. 1.0
fwd = {h: (px.shift(-h) / px - 1).reindex(alpha.index) for h in HORIZONS}

day = pd.DataFrame({"today's move ($)": d1.loc[SHOW_DAY], "raw score": raw_signal(4).loc[SHOW_DAY],
                    "rank": alpha.loc[SHOW_DAY], "next day's return (%)": 100 * fwd[1].loc[SHOW_DAY]})
day["rank of that return"] = day["next day's return (%)"].rank(pct=True)
print(f"One day, {SHOW_DAY.date()}")
print(day.round(2).to_string())
print(f"coefficient that day: {row_ic(alpha.loc[[SHOW_DAY]].values, fwd[1].loc[[SHOW_DAY]].values)[0]:.2f}")


def daily_ic(h, years=None):
    ok = fwd[h].notna().all(axis=1)
    if years is not None:
        ok &= alpha.index.year.isin(years)
    return row_ic(alpha[ok].values, fwd[h][ok].values), fwd[h][ok].values


def luck_band(ret, reps=2000):
    """What the average coefficient would be with no signal: deal each day's five ranks to the
    tickers at random, average over the days, repeat. Returns the middle 95% of those averages."""
    base = np.tile(np.arange(1.0, 6.0), (len(ret), 1))
    means = [row_ic(rng.permuted(base, axis=1), ret).mean() for _ in range(reps)]
    return np.percentile(means, [2.5, 97.5])


ic1, ret1 = daily_ic(1)
lo1, hi1 = luck_band(ret1)
print()
print(f"All {len(ic1)} days, next-day return: average coefficient {ic1.mean():+.3f}, day-to-day sd {ic1.std():.2f}, "
      f"days above 0: {100 * (ic1 > 0).mean():.0f}%")
print(f"What luck alone gives for that average (middle 95% of 2000 shuffles): {lo1:+.3f} to {hi1:+.3f}")

print()
print("By horizon")
hz = []
for h in HORIZONS:
    ic, ret = daily_ic(h)
    lo, hi = (lo1, hi1) if h == 1 else luck_band(ret)                    # one band per horizon, quoted everywhere
    hz.append({"days ahead": h, "average coefficient": ic.mean(), "luck low": lo, "luck high": hi})
hz = pd.DataFrame(hz).set_index("days ahead")
print(hz.round(3).to_string())

print()
print("By year, next-day return")
yr = []
for y in range(2020, 2026):
    ic, ret = daily_ic(1, [y])
    lo, hi = luck_band(ret, 1000)
    yr.append({"year": y, "days": len(ic), "average coefficient": ic.mean(), "luck low": lo, "luck high": hi})
yr = pd.DataFrame(yr).set_index("year")
print(yr.round(3).to_string())

moved = (alpha.values[1:] != alpha.values[:-1]).any(axis=1)             # the ranking differs from the day before
print()
print(f"The ranking differs from the previous day's on {100 * moved.mean():.0f}% of days")

print()
copy = raw_signal(5).rank(axis=1, pct=True).dropna()                     # the near copy: same rule, five-day window
both = alpha.index.intersection(copy.index)
same = row_ic(alpha.loc[both].values, copy.loc[both].values)
print(f"Near copy (window 5 instead of 4): average daily rank correlation with the alpha {same.mean():.2f}; "
      f"identical ranking on {100 * (alpha.loc[both].values == copy.loc[both].values).all(axis=1).mean():.0f}% of days")
icc, _ = daily_ic(1)
okc = fwd[1].loc[both].notna().all(axis=1)
print(f"Near copy's own average coefficient, next-day return: {row_ic(copy.loc[both][okc].values, fwd[1].loc[both][okc].values).mean():+.3f}")

# ---------------------------------------------------------------- charts
cs.apply()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
real, luck = sim[500]
bins = np.linspace(-0.15, 0.25, 41)
ax1.hist(luck, bins=bins, color=cs.BLUE, alpha=0.55, label="shuffled scores: no signal")
ax1.hist(real, bins=bins, color=cs.MAROON, alpha=0.6, label=f"simulated signal, strength {TRUE_IC} built in")
ax1.axvline(0, color=cs.GREY, lw=0.8)
ax1.set_xlabel("One day's coefficient across 500 simulated stocks")
ax1.set_ylabel(f"Number of days (of {DAYS})")
cs.title(ax1, "One day at a time, a real signal and luck overlap", 1)
ax1.legend()

n_days = np.arange(1, DAYS + 1)
ax2.plot(n_days, np.cumsum(real) / n_days, color=cs.MAROON, label=f"simulated signal, strength {TRUE_IC} built in")
ax2.plot(n_days, np.cumsum(luck) / n_days, color=cs.BLUE, label="shuffled scores: no signal")
ax2.axhline(TRUE_IC, color=cs.GREY, lw=0.8, ls="--")
ax2.axhline(0, color=cs.GREY, lw=0.8)
cs.note(ax2, f"after {DAYS} days: {real.mean():.3f}", (DAYS, real.mean()), (-50, -30))
cs.note(ax2, f"after {DAYS} days: {luck.mean():.3f}", (DAYS, luck.mean()), (-50, 26))
ax2.set_xlabel("Days averaged so far")
ax2.set_ylabel("Average coefficient so far")
cs.title(ax2, "Averaged over many days, the two separate", 2)
ax2.legend()
cs.save(fig, OUT / "signal-and-luck.svg")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
ax1.fill_between(hz.index, hz["luck low"], hz["luck high"], color=cs.GREY, alpha=0.3, label="what luck alone gives (middle 95%)")
ax1.plot(hz.index, hz["average coefficient"], color=cs.MAROON, marker="o", ms=4, label="the alpha, ranked across the five tickers")
ax1.axhline(0, color=cs.GREY, lw=0.8)
ax1.axhline(0.05, color=cs.GREEN, lw=0.8, ls="--", label="_")
cs.note(ax1, "0.05, the guideline for a good forecaster", (10, 0.05), (0, 16), dot=False)
ax1.set_ylim(-0.04, 0.075)
cs.note(ax1, f"1 day: {hz['average coefficient'][1]:+.3f}", (1, hz["average coefficient"][1]), (26, 22))
ax1.set_xticks(HORIZONS)
ax1.set_xlabel("Days ahead the return is measured over")
ax1.set_ylabel("Average coefficient\n(2020 to 2025)")
cs.title(ax1, "At every horizon the alpha sits inside the band of luck", 1)
ax1.legend()

x = np.arange(len(yr))
ax2.bar(x, yr["luck high"] - yr["luck low"], bottom=yr["luck low"], width=0.7, color=cs.GREY, alpha=0.3,
        label="what luck alone gives in one year (middle 95%)")
ax2.plot(x, yr["average coefficient"], "o", color=cs.MAROON, ms=6, label="the alpha, next-day return")
ax2.axhline(0, color=cs.GREY, lw=0.8)
ax2.set_xticks(x, [str(y) for y in yr.index])
ax2.set_xlabel("Year")
ax2.set_ylabel("Average coefficient\nin that year")
ax2.set_ylim(-0.085, 0.085)
cs.title(ax2, "One year at a time: no year leaves the band", 2)
ax2.legend()
cs.save(fig, OUT / "alpha-and-luck.svg")
