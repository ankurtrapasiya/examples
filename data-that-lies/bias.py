# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Data that lies: the bugs that look like alpha".

Part 1 uses made-up round numbers for a few well-known names, so every number can be redone by
hand: a split, a dividend, missing prices, a list that lost its failed stocks, a rule that reads
today's close, and many rules tested at once.
Part 2 makes three of the errors on purpose on the blog data (SPY and NVDA, 2020-2025).
Run:  uv run examples/data-that-lies/bias.py
"""
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("data-that-lies")
K = np.sqrt(252)
Z = NormalDist()


def p(label, value):
    print(f"{label:<72} {value}")


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: COST and a 3-for-1 split ==")
cost = pd.Series([594.0, 600.0, 201.0, 204.0], index=[1, 2, 3, 4])
n_split, split_day = 3, 3
shares = pd.Series([1, 1, n_split, n_split], index=cost.index)
cost_adj = cost.where(cost.index >= split_day, cost / n_split)      # earlier prices times 1/N
for d in cost.index:
    p(f"day {d}: raw close / shares / value of the holding / adjusted close",
      f"{cost[d]:.0f} / {shares[d]} / {cost[d] * shares[d]:.0f} / {cost_adj[d]:.0f}")
p("split day: return of the raw close / of the holding / of the adjusted close",
  f"{cost[3] / cost[2] - 1:+.1%} / {cost[3] * 3 / cost[2] - 1:+.1%} / {cost_adj[3] / cost_adj[2] - 1:+.1%}")
assert np.allclose(cost_adj.pct_change().dropna(), (cost * shares).pct_change().dropna())

print("\n== made-up: KO and a $1 dividend ==")
ko_before, ko_after, div = 80.0, 79.0, 1.0
mult = (ko_before - div) / ko_before
p("multiplier for earlier prices: (80 - 1) / 80", f"{mult:.4f}")
p("adjusted close the day before: 80 x multiplier", f"{ko_before * mult:.2f}")
p("return of the raw close / of the holder (share plus cash) / of the adjusted close",
  f"{ko_after / ko_before - 1:+.2%} / {(ko_after + div) / ko_before - 1:+.2%} / {ko_after / (ko_before * mult) - 1:+.2%}")

print("\n== made-up: JPM with missing prices ==")
jpm = pd.Series([np.nan, 200.0, np.nan, np.nan, 206.0, 208.0], index=[1, 2, 3, 4, 5, 6])
filled = jpm.ffill().bfill()                 # forward first, backward only where nothing came before
wrong = jpm.bfill()                          # backward first: a later price lands on an earlier day
p("as recorded", " ".join("-" if np.isnan(v) else f"{v:.0f}" for v in jpm))
p("filled forward, then backward", " ".join(f"{v:.0f}" for v in filled))
p("filled backward first (wrong)", " ".join(f"{v:.0f}" for v in wrong))
p("daily returns after the right fill, days 2 to 6", " ".join(f"{v:+.2%}" for v in filled.pct_change().dropna()))

print("\n== made-up: a list of five stocks, two of which failed ==")
start = 100.0
end = pd.Series({"AAPL": 120.0, "JPM": 110.0, "COST": 115.0, "X": 20.0, "Y": 40.0})
alive = pd.Series({"AAPL": True, "JPM": True, "COST": True, "X": False, "Y": False})
ret = end / start - 1
for t in end.index:
    p(f"{t}: last price / return / still listed", f"{end[t]:.0f} / {ret[t]:+.0%} / {'yes' if alive[t] else 'no'}")
p("average return: all five / the three still listed / gap in points",
  f"{ret.mean():+.0%} / {ret[alive].mean():+.0%} / {100 * (ret[alive].mean() - ret.mean()):.0f}")

print("\n== made-up: MSFT and a rule that reads today's close ==")
msft = pd.Series([400.0, 408.0, 404.0, 412.0, 408.0, 416.0], index=[1, 2, 3, 4, 5, 6])
r_m = msft.pct_change()
up = msft > msft.shift(1)                              # known only at the close of the day
cheat = (1 + r_m.where(up, 0).fillna(0)).prod() - 1    # holds on the up days themselves
honest = (1 + r_m.where(up.shift(1, fill_value=False), 0).fillna(0)).prod() - 1   # holds the day after
for d in msft.index[1:]:
    p(f"day {d}: close / return / up day / held by the wrong test / held by the right test",
      f"{msft[d]:.0f} / {r_m[d]:+.2%} / {'yes' if up[d] else 'no'} / {'yes' if up[d] else 'no'} / {'yes' if up.shift(1, fill_value=False)[d] else 'no'}")
p("five days: wrong test / right test / holding every day", f"{cheat:+.2%} / {honest:+.2%} / {msft[6] / msft[1] - 1:+.2%}")

print("\n== made-up: MSFT and an average over all six days ==")
def high_days(s, past_only):
    avg = s.expanding().mean() if past_only else s.mean()
    return s > avg
full6, past6 = high_days(msft, False), high_days(msft, True)
full5, past5 = high_days(msft[:5], False), high_days(msft[:5], True)
p("average of all six closes / of the first five", f"{msft.mean():.1f} / {msft[:5].mean():.1f}")
p("average so far, days 1 to 6", " ".join(f"{v:.1f}" for v in msft.expanding().mean()))
p("'high' days with the six-day average", " ".join(str(d) for d in full6[full6].index))
p("'high' days with the average so far", " ".join(str(d) for d in past6[past6].index))
p("day 6 removed: 'high' days with the five-day average", " ".join(str(d) for d in full5[full5].index))
p("day 6 removed: 'high' days with the average so far", " ".join(str(d) for d in past5[past5].index))
p("days 1 to 5 whose mark changed when day 6 was removed: all-days average / average so far",
  f"{(full6[:5] != full5).sum()} / {(past6[:5] != past5).sum()}")

print("\n== made-up: many rules that know nothing, each with a 5% chance of a lucky pass ==")
alpha = 0.05
for m in [1, 20, 100, 1000]:
    p(f"{m} rules: expected lucky passes / chance of at least one / chance allowed per rule (0.05 / m)",
      f"{alpha * m:.2f} / {1 - (1 - alpha) ** m:.1%} / {alpha / m:.4%}")
p("t beyond which 5% of know-nothing rules fall, either direction", f"{Z.inv_cdf(1 - alpha / 2):.2f}")
p("the same for a chance of 0.25% (20 rules)", f"{Z.inv_cdf(1 - alpha / 20 / 2):.2f}")

# ------------------------------------------------------- part 2: real data ----
px = md.prices()
r = md.daily_returns(px)
p("\nprices: days / missing values / first day / last day",
  f"{len(px)} / {int(px.isna().sum().sum())} / {px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("tickers with a price on the last day of the file", f"{int(px.iloc[-1].notna().sum())} of {px.shape[1]}")

print("\n== step 1: NVDA with its 10-for-1 split of June 2024 put back ==")
split_date = pd.Timestamp("2024-06-10")                       # first day traded at the split price
nv = px["NVDA"]
nv_raw = nv.where(nv.index >= split_date, nv * 10)            # undo the split's 1/10 on earlier prices
before = nv.index[nv.index < split_date][-1]
p(f"adjusted close on {before:%d %B} / on {split_date:%d %B %Y}", f"{nv[before]:.3f} / {nv[split_date]:.3f}")
p("with the split put back: the same two days", f"{nv_raw[before]:.2f} / {nv_raw[split_date]:.2f}")
p("return on the split day: adjusted / split put back", f"{nv[split_date] / nv[before] - 1:+.2%} / {nv_raw[split_date] / nv_raw[before] - 1:+.2%}")
y24, y24_raw = nv.loc["2024"], nv_raw.loc["2024"]
last23 = nv.loc[:"2023"].index[-1]                            # 2024's return starts from 2023's last close
p("return over 2024: adjusted / split put back", f"{y24.iloc[-1] / nv[last23] - 1:+.1%} / {y24_raw.iloc[-1] / nv_raw[last23] - 1:+.1%}")
p("adjusted closes: end of 2023 / first of 2024 / end of 2024", f"{nv[last23]:.3f} / {y24.iloc[0]:.3f} / {y24.iloc[-1]:.2f}")
p("closes with the split put back: end of 2023 / end of 2024", f"{nv_raw[last23]:.2f} / {y24_raw.iloc[-1]:.2f}")
worst = nv.pct_change().loc["2024"]
p("largest one-day fall of 2024 in the adjusted prices", f"{worst.min():+.2%} on {worst.idxmin():%d %B %Y}")

print("\n== step 2: one missing shift ==")
fast, slow = px["SPY"].rolling(20).mean(), px["SPY"].rolling(100).mean()
in_mkt = (fast > slow).astype(float).reindex(r.index).fillna(0)
x_cheat = (1 + in_mkt * r["SPY"]).prod() - 1
x_honest = (1 + in_mkt.shift(1).fillna(0) * r["SPY"]).prod() - 1
p("20/100 crossover on SPY: position used the same day / the next day", f"{x_cheat:+.1%} / {x_honest:+.1%}")
p("the difference, in percentage points", f"{100 * (x_cheat - x_honest):.1f}")
p("times the position changed / days on which the two tests earn different returns",
  f"{int((in_mkt.diff().abs() > 0).sum())} / {int((in_mkt * r['SPY'] != in_mkt.shift(1).fillna(0) * r['SPY']).sum())}")

print("\n== step 3: a volatility flag built with the whole sample's average ==")
vol = r["SPY"].rolling(20).std()

def flags(v):
    """Days more than one standard deviation above the average: whole sample, and so far."""
    return (v - v.mean()) / v.std() > 1, (v - v.expanding().mean()) / v.expanding().std() > 1

f_full, f_past = flags(vol)
p("days flagged: whole-sample average / average so far / by both", f"{f_full.sum()} / {f_past.sum()} / {(f_full & f_past).sum()}")
p("first day flagged: whole-sample average / average so far", f"{f_full.idxmax():%d %B %Y} / {f_past.idxmax():%d %B %Y}")
p("highest 20-day volatility (% a year) / its day", f"{md.ANNUALISE * vol.max():.1f} / {vol.idxmax():%d %B %Y}")
p("days flagged in 2022: whole-sample average / average so far", f"{f_full.loc['2022'].sum()} / {f_past.loc['2022'].sum()}")
p(f"days of 20-day volatility up to {f_past.idxmax():%d %B %Y}, the average so far's first flag", f"{vol.loc[:f_past.idxmax()].notna().sum()}")
for name, f_ in [("whole-sample average", f_full), ("average so far", f_past)]:
    by_month = f_[f_].groupby(f_[f_].index.strftime("%Y-%m")).size()
    p(f"days flagged by month, {name}", " ".join(f"{k}:{v}" for k, v in by_month.items()))
p("whole-sample average / standard deviation / their sum, 20-day volatility (% a year)",
  f"{md.ANNUALISE * vol.mean():.1f} / {md.ANNUALISE * vol.std():.1f} / {md.ANNUALISE * (vol.mean() + vol.std()):.1f}")
cut = vol.loc[:"2023"]                                        # the same flag, as if the data ended in 2023
c_full, c_past = flags(cut)
p("the same three with the data cut at the end of 2023",
  f"{md.ANNUALISE * cut.mean():.1f} / {md.ANNUALISE * cut.std():.1f} / {md.ANNUALISE * (cut.mean() + cut.std()):.1f}")
p("days to the end of 2023 flagged: all data / data cut at 2023 (whole-sample average)", f"{f_full.loc[:'2023'].sum()} / {c_full.sum()}")
changed = f_full.loc[:"2023"] != c_full
p("days whose flag changed when 2024-2025 was removed: whole-sample / so far", f"{changed.sum()} / {(f_past.loc[:'2023'] != c_past).sum()}")
p("of the changed flags, in 2022", f"{changed.loc['2022'].sum()}")

print("\n== step 4: 1,000 coin-flip rules that know nothing ==")
tr, te = r.loc[:"2023"], r.loc["2024":]
rng = np.random.default_rng(1)
N = 1000
sig_tr = rng.choice([-1.0, 1.0], size=(N, len(tr)))
sig_te = rng.choice([-1.0, 1.0], size=(N, len(te)))
pnl_tr, pnl_te = sig_tr * tr["SPY"].to_numpy(), sig_te * te["SPY"].to_numpy()
sh_tr = K * pnl_tr.mean(1) / pnl_tr.std(1, ddof=1)
sh_te = K * pnl_te.mean(1) / pnl_te.std(1, ddof=1)
t_tr = pnl_tr.mean(1) / pnl_tr.std(1, ddof=1) * np.sqrt(len(tr))
t_te = pnl_te.mean(1) / pnl_te.std(1, ddof=1) * np.sqrt(len(te))
lucky = t_tr > 2
p("daily returns: 2020-2023 / 2024-2025", f"{len(tr)} / {len(te)}")
p("chance of t above 2 for a rule that knows nothing / expected of 1,000", f"{1 - Z.cdf(2):.2%} / {N * (1 - Z.cdf(2)):.1f}")
p("rules with t above 2 on 2020-2023", f"{lucky.sum()}")
p("their average Sharpe on 2020-2023 / on 2024-2025", f"{sh_tr[lucky].mean():.2f} / {sh_te[lucky].mean():+.2f}")
p("of them, with a Sharpe below zero on 2024-2025", f"{(sh_te[lucky] < 0).sum()}")
p("their Sharpe: lowest and highest on 2020-2023 / on 2024-2025",
  f"{sh_tr[lucky].min():.2f} to {sh_tr[lucky].max():.2f} / {sh_te[lucky].min():+.2f} to {sh_te[lucky].max():+.2f}")
p("all 1,000: average Sharpe on 2020-2023 / on 2024-2025", f"{sh_tr.mean():+.2f} / {sh_te.mean():+.2f}")
p("all 1,000: with t above 2 on 2024-2025", f"{(t_te > 2).sum()}")
best = sh_tr.argmax()
p("the best of 1,000: Sharpe on 2020-2023 / on 2024-2025 / t on 2020-2023", f"{sh_tr[best]:.2f} / {sh_te[best]:+.2f} / {t_tr[best]:.2f}")
p("correlation of the two Sharpe ratios across the 1,000", f"{np.corrcoef(sh_tr, sh_te)[0, 1]:+.2f}")
bonf = Z.inv_cdf(1 - 0.05 / N)
p("Bonferroni: chance allowed per rule / t needed (one direction) / rules that clear it", f"{0.05 / N:.3%} / {bonf:.2f} / {(t_tr > bonf).sum()}")

# ----------------------------------------------------------------- charts ----
cs.apply()

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "NVDA in 2024: the adjusted close, and the same prices with the split put back")
ax.plot(y24_raw.index, y24_raw, color=cs.MAROON, label="NVDA close with the 10-for-1 split put back (dollars)")
ax.plot(y24.index, y24, color=cs.BLUE, label="NVDA adjusted close (dollars)")
cs.note(ax, f"{before:%-d %B}: {nv_raw[before]:,.0f}", (before, nv_raw[before]), (-14, -18))
cs.note(ax, f"{split_date:%-d %B}: {nv_raw[split_date]:,.0f}", (split_date, nv_raw[split_date]), (16, 22))
ax.set_ylim(0, None)
ax.set_xlabel("Date")
ax.set_ylabel("Price of one share (dollars)")
ax.legend()
cs.save(fig, OUT / "split.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "The same volatility flag built two ways marks different days")
av = md.ANNUALISE * vol
ax.plot(av.index, av, color=cs.GREY, lw=1, label="SPY 20-day volatility (% a year)")
ax.plot(av.index, av.where(f_full), color=cs.MAROON, lw=2.4, label="flagged with the average of all of 2020 to 2025")
ax.plot(av.index, av.where(f_past), "o", ms=2.2, color=cs.BLUE, label="flagged with the average so far")
d_past, d_full = f_past.idxmax(), f_full.idxmax()
cs.note(ax, f"{d_full:%-d %b %Y}: first flag, all-years average", (d_full, av[d_full]), (60, 85))
cs.note(ax, f"{d_past:%-d %b %Y}: first flag, average so far", (d_past, av[d_past]), (70, 85))
ax.set_xlabel("Date")
ax.set_ylabel("Volatility (% a year)")
ax.legend()
cs.save(fig, OUT / "flag.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "1,000 coin-flip rules: Sharpe ratio where they were picked against out of sample")
ax.scatter(sh_tr, sh_te, s=6, color=cs.GREY, alpha=0.5, rasterized=True, label="one rule")
ax.scatter(sh_tr[lucky], sh_te[lucky], s=16, color=cs.MAROON, label="one of the 23 with t above 2 on 2020 to 2023")
ax.axhline(0, color=cs.GREY, lw=0.8)
ax.axvline(0, color=cs.GREY, lw=0.8)
cs.note(ax, f"best of {N:,}: {sh_tr[best]:.2f}, then {sh_te[best]:+.2f}", (sh_tr[best], sh_te[best]), (-4, 30))
ax.set_ylim(top=sh_te.max() + 0.6)
ax.set_xlabel("Sharpe ratio on 2020 to 2023 (the years used to pick)")
ax.set_ylabel("Sharpe ratio on 2024 to 2025 (out of sample)")
ax.legend()
cs.save(fig, OUT / "coins.svg")
