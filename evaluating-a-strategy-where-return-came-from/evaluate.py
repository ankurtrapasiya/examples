# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Evaluating a strategy: where the return came from".

Part 1 uses made-up round numbers for a rule that trades three well-known names (DIS, WMT, CVX),
so every number can be redone by hand: benchmarks, drawdown, turnover, the split of a return,
an out-of-sample test and the count of settings tried.
Part 2 evaluates one rule on the blog data (SPY, NVDA, GS, XOM, GLD, 2021 to October 2025): each
ticker gets a 20% slice, held while its 50-day average close is above its 200-day average
(decided at yesterday's close) and in cash, earning nothing, otherwise.
Run:  uv run examples/evaluating-a-strategy-where-return-came-from/evaluate.py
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

OUT = cs.out_dir("evaluating-a-strategy-where-return-came-from")
D = md.TRADING_DAYS
Z = NormalDist()
COST = 0.001                                   # cost rate: 0.1% of the dollars traded
START = "2021-01-01"                           # every window up to 250 days exists by then


def p(label, value):
    print(f"{label:<74} {value}")


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: four years of a rule on DIS, WMT and CVX, next to cash, a market index and the three stocks held ==")
yr = pd.DataFrame({"market index": [10, -10, 15, 12], "three held": [30, -20, 25, 25], "rule": [20, 2, 8, 18]},
                  index=[1, 2, 3, 4]) / 100
for y in yr.index:
    p(f"year {y}: market index / three held / rule", " / ".join(f"{v:+.0%}" for v in yr.loc[y]))
tot, avg = (1 + yr).prod() - 1, yr.mean()
p("all four years: market index / three held / rule", " / ".join(f"{v:+.1%}" for v in tot))
p("average a year: market index / three held / rule", " / ".join(f"{v:.2%}" for v in avg))
p("the rule's four years multiplied: 1.20 x 1.02 x 1.08 x 1.18", f"{(1 + yr['rule']).prod():.4f}")
p("three held minus cash / minus market index (points, all four years)",
  f"{100 * tot['three held']:+.1f} / {100 * (tot['three held'] - tot['market index']):+.1f}")
p("rule minus cash / minus market index / minus three held (points, all four years)",
  f"{100 * tot['rule']:+.1f} / {100 * (tot['rule'] - tot['market index']):+.1f} / {100 * (tot['rule'] - tot['three held']):+.1f}")
p("years in which the rule beat the three held", " ".join(str(y) for y in yr.index[yr["rule"] > yr["three held"]]))
assert round(100 * tot["rule"], 1) - round(100 * tot["market index"], 1) == 28.5
assert round(round(100 * tot["rule"], 1) - round(100 * tot["three held"], 1), 1) == -6.5

print("\n== made-up: Sharpe ratio from a yearly average and a yearly volatility ==")
vol_made = {"three held": 0.20, "rule": 0.10}
for k, v in vol_made.items():
    p(f"{k}: average a year / volatility a year / Sharpe ratio", f"{avg[k]:.1%} / {v:.0%} / {avg[k] / v:.2f}")

print("\n== made-up: eight month-end values of the rule's portfolio, and the drawdown ==")
val = pd.Series([10_000, 11_000, 12_000, 10_800, 9_000, 9_900, 12_000, 12_600.0], index=range(1, 9))
hwm = val.cummax()                             # high watermark: the highest value so far
dd_m = val / hwm - 1
for m in val.index:
    p(f"month {m}: value / high watermark / drawdown", f"{val[m]:,.0f} / {hwm[m]:,.0f} / {dd_m[m]:.1%}")
low, peak = dd_m.idxmin(), val.loc[:dd_m.idxmin()].idxmax()
back = val.loc[low:][val.loc[low:] >= hwm[low]].index[0]
p("maximum drawdown / month of the peak / of the low / value reaches the peak again", f"{dd_m.min():.1%} / {peak} / {low} / {back}")
p("months from the peak until the value reaches it again", f"{back - peak}")
p("months with the value below the high watermark", " ".join(str(m) for m in val.index[val < hwm]))
p("gain needed from the low to reach the peak again: 12,000 / 9,000 - 1", f"{hwm[low] / val[low] - 1:+.1%}")
assert dd_m.min() == -0.25 and back - peak == 4 and list(val.index[val < hwm]) == [4, 5, 6]

print("\n== made-up: turnover and cost ==")
port, trade, n_trades, gross = 30_000, 10_000, 12, avg["rule"]
to_slow = n_trades * trade / port
p("slow rule: dollars traded a year / turnover a year", f"{n_trades * trade:,} / {to_slow:.0%}")
p("slow rule: cost a year at 0.1% / return before cost / after cost", f"{to_slow * COST:.2%} / {gross:.1%} / {gross - to_slow * COST:.1%}")
to_fast = D * 1.0                              # the whole portfolio traded every day
p("fast rule: turnover a year / cost a year at 0.1% / the same 12.0% after cost", f"{to_fast:,.0%} / {to_fast * COST:.1%} / {gross - to_fast * COST:+.1%}")
assert abs(to_slow * COST - 0.004) < 1e-12 and abs(to_fast * COST - 0.252) < 1e-12

print("\n== made-up: where the rule's 12.0% a year came from ==")
beta_rule, beta_held, se_alpha = 0.6, 1.0, 0.03
a_rule, a_held = avg["rule"] - beta_rule * avg["market index"], avg["three held"] - beta_held * avg["market index"]
p("rule: beta / market's part / alpha", f"{beta_rule} / {beta_rule * avg['market index']:.2%} / {a_rule:.2%}")
p("rule: alpha's standard error / t-statistic", f"{se_alpha:.1%} / {a_rule / se_alpha:.2f}")
p("three held: beta / market's part / alpha", f"{beta_held} / {beta_held * avg['market index']:.2%} / {a_held:.2%}")
stock_r = pd.Series({"DIS": 0.09, "WMT": 0.12, "CVX": 0.24})
c_held = stock_r / 3                           # weight x return: a third of the money in each
c_rule = pd.Series({"DIS": 0.025, "WMT": 0.035, "CVX": 0.060})
for t in stock_r.index:
    p(f"{t}: return a year / part of the three held / part of the rule / active return",
      f"{stock_r[t]:.0%} / {c_held[t]:.1%} / {c_rule[t]:.1%} / {c_rule[t] - c_held[t]:+.1%}")
p("sum: three held / rule / active return", f"{c_held.sum():.1%} / {c_rule.sum():.1%} / {c_rule.sum() - c_held.sum():+.1%}")
p("CVX's share of the three held's return", f"{c_held['CVX'] / c_held.sum():.0%}")
gap = yr["rule"] - yr["three held"]
p("yearly active returns (rule minus three held) / their sum / their average",
  " ".join(f"{v:+.0%}" for v in gap) + f" / {gap.sum():+.0%} / {gap.mean():+.1%}")
p("three parts: market / choice of stocks (held minus market) / rule (rule minus held) / total",
  f"{avg['market index']:.2%} / {avg['three held'] - avg['market index']:.2%} / {avg['rule'] - avg['three held']:+.2%} / {avg['rule']:.2%}")
assert abs(c_held.sum() - avg["three held"]) < 1e-12 and abs(c_rule.sum() - avg["rule"]) < 1e-12
assert abs(gap.mean() - (avg["rule"] - avg["three held"])) < 1e-12

print("\n== made-up: four settings chosen on two years, tested on the next two ==")
sett = pd.DataFrame({"first": [1.6, 1.2, 0.9, 0.7], "second": [0.4, 0.9, 1.0, 0.6]}, index=list("ABCD"))
for s in sett.index:
    p(f"setting {s}: Sharpe ratio on the first two years / on the next two", f"{sett.loc[s, 'first']} / {sett.loc[s, 'second']}")
p("three held: Sharpe ratio on the first two years / on the next two", "0.8 / 0.9")
p("best setting on the first two years / its place on the next two",
  f"{sett['first'].idxmax()} / {int(sett['second'].rank(ascending=False)[sett['first'].idxmax()])} of {len(sett)}")
yrs_made, m_made = 2, len(sett)
t_a = sett.loc["A", "first"] * np.sqrt(yrs_made)
p("setting A: t-statistic = Sharpe ratio x root of the years", f"{sett.loc['A', 'first']} x {np.sqrt(yrs_made):.4f} = {t_a:.2f}")
p("bar for one test at 5% / chance allowed for each of 4 tests / bar for 4 tests",
  f"{Z.inv_cdf(1 - 0.05 / 2):.2f} / {0.05 / m_made:.2%} / {Z.inv_cdf(1 - 0.05 / m_made / 2):.2f}")

# ------------------------------------------------------- part 2: real data ----
try:
    px = md.prices()
except (OSError, KeyError) as e:
    sys.exit(f"cannot read the prices file data/prices.csv: {e}")
r_all = md.daily_returns(px)


def weights(tickers, fast=50, slow=200):
    """Each ticker's weight for day t, decided from closes up to day t-1."""
    sub = px[tickers]
    on = (sub.rolling(fast).mean() > sub.rolling(slow).mean()).astype(float)
    return (on / len(tickers)).shift(1).loc[r_all.index]


def run(tickers, fast=50, slow=200, start=START, end=None):
    """Daily net return of the rule and the turnover behind it, on [start, end]."""
    w = weights(tickers, fast, slow).loc[start:end]
    r = r_all[tickers].loc[start:end]
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()   # buying the first positions counts too
    gross = (w * r).sum(axis=1)
    return gross - COST * turnover, gross, turnover, w


def stats(ret, turnover=None):
    v = (1 + ret).cumprod()
    years = len(ret) / D
    out = {
        "total": v.iloc[-1] - 1,
        "avg": ret.mean() * D,
        "vol": ret.std() * np.sqrt(D),
        "sharpe": ret.mean() / ret.std() * np.sqrt(D) if ret.std() > 0 else np.nan,   # risk-free taken as 0
        "maxdd": (v / v.cummax() - 1).min(),
    }
    out["turnover"] = np.nan if turnover is None else turnover.sum() / years
    return out


def fmt(s):
    t = "" if np.isnan(s["turnover"]) else f"  turnover {100 * s['turnover']:5.0f}%/yr"
    return (f"total {100 * s['total']:+6.1f}%  average a year {100 * s['avg']:5.2f}%  vol {100 * s['vol']:5.2f}%"
            f"  Sharpe {s['sharpe']:5.2f}  max drawdown {100 * s['maxdd']:6.1f}%{t}")


def under_water(v):
    """Longest run of days below the high watermark, with its first and last day."""
    below = v < v.cummax()
    run_id = (below != below.shift()).cumsum()[below]
    longest = run_id.value_counts().idxmax()
    days = run_id.index[run_id == longest]
    return len(days), days[0].date(), days[-1].date()


def alpha_beta(y, x):
    """Intercept and slope of y on x, with the intercept's standard error (all daily)."""
    X = np.column_stack([np.ones(len(x)), x.values])
    coef, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ coef
    se = np.sqrt(np.diag(resid @ resid / (len(resid) - 2) * np.linalg.inv(X.T @ X)))
    return coef[0], coef[1], se[0], 1 - resid.var() / y.var()


T = md.TICKERS
net, gross, to, w = run(T)
r = r_all.loc[START:]
spy = r["SPY"]
ew = r[T].mean(axis=1)                         # 20% in each, set again every day
cash = pd.Series(0.0, index=r.index)
print(f"\nPrices: adjusted closes, {px.index[0].date()} to {px.index[-1].date()}")
print(f"Evaluation window: {r.index[0].date()} to {r.index[-1].date()}, {len(r)} days, {len(r) / D:.2f} years")

print("\n== step 1: the rule against three benchmarks, same dates ==")
S = {"rule, net of 0.1% costs": stats(net, to), "rule, before costs": stats(gross, to),
     "cash (earning nothing)": stats(cash), "SPY, held": stats(spy),
     "five tickers, 20% each, held": stats(ew)}
for k, s in S.items():
    p(f"  {k}", fmt(s))
R, H, M = S["rule, net of 0.1% costs"], S["five tickers, 20% each, held"], S["SPY, held"]
p("  $10,000 became: rule / SPY / five held", f"{10_000 * (1 + R['total']):,.0f} / {10_000 * (1 + M['total']):,.0f} / {10_000 * (1 + H['total']):,.0f}")
p("  rule minus cash / minus SPY / minus the five held (total return, points)",
  f"{100 * R['total']:+.1f} / {100 * (R['total'] - M['total']):+.1f} / {100 * (R['total'] - H['total']):+.1f}")
for s in (R, M, H):                            # the Sharpe ratio redoes from the two-decimal cells
    assert round(round(100 * s["avg"], 2) / round(100 * s["vol"], 2), 2) == round(s["sharpe"], 2)

print("\n== step 2: risk, turnover and cost ==")
v, vs, ve = (1 + net).cumprod(), (1 + spy).cumprod(), (1 + ew).cumprod()
dd, dds, dde = v / v.cummax() - 1, vs / vs.cummax() - 1, ve / ve.cummax() - 1
for name, val_, d_ in (("rule", v, dd), ("SPY", vs, dds), ("five held", ve, dde)):
    n_, a_, b_ = under_water(val_)
    p(f"  {name}: maximum drawdown / peak before it / day of the low",
      f"{100 * d_.min():.1f}% / {val_.loc[:d_.idxmin()].idxmax().date()} / {d_.idxmin().date()}")
    p(f"  {name}: longest run of days below the high watermark / from / to", f"{n_} / {a_} / {b_}")
p("  average share of the money invested", f"{100 * w.sum(axis=1).mean():.0f}%")
n_first, n_later = int((w.iloc[0] > 0).sum()), int((w.diff().abs() > 0).sum().sum())
p("  tickers bought on the first day / position changes after it / trades of 20% in all", f"{n_first} / {n_later} / {n_first + n_later}")
p("  the turnover from the count: trades x 20% x 252 / days", f"{n_first + n_later} x 20% x {D} / {len(r):,} = {100 * (n_first + n_later) * 0.2 * D / len(r):.0f}%")
assert abs((n_first + n_later) * 0.2 / (len(r) / D) - R["turnover"]) < 1e-9
p("  turnover a year / cost a year at 0.1% / cost over the whole test (points, simple sum)",
  f"{100 * R['turnover']:.0f}% / {100 * COST * R['turnover']:.2f}% / {100 * COST * to.sum():.2f}")
p("  Sharpe ratio before costs / after costs", f"{S['rule, before costs']['sharpe']:.2f} / {R['sharpe']:.2f}")
drift = (0.2 * (1 + r[T])).div(1 + ew, axis=0)      # the five held: each weight at the close, before it is set to 20% again
tb = (drift - 0.2).abs().sum(axis=1)                # dollars traded each day to set 20% again, as a share of the value
to_b = tb.sum() / (len(r) / D)
p("  five held: turnover a year from setting 20% again every day / its cost at 0.1% (not charged)", f"{100 * to_b:.1f}% / {100 * COST * to_b:.2f}%")
ew_c = ew - COST * tb                               # the five held if those trades paid the cost rate
close_w = (w * (1 + r[T])).div(1 + gross, axis=0)   # the rule: each weight at the close, before any trade
full = (w - close_w.shift(1)).abs().sum(axis=1)     # every trade needed to hold the day's weights
full.iloc[0] = to.iloc[0]
to_u = (full.sum() - to.sum()) / (len(r) / D)       # the part of the rule's trading that is not charged
net_c = gross - COST * full
p("  rule: turnover a year from setting each held slice to 20% again (not charged) / its cost at 0.1%", f"{100 * to_u:.0f}% / {100 * COST * to_u:.2f}%")
Hc, Rc = stats(ew_c), stats(net_c)
p("  five held, charged for those trades", fmt(Hc) + f"  alpha {100 * D * alpha_beta(ew_c, spy)[0]:+.2f}%")
p("  rule, charged for those trades too", fmt(Rc) + f"  alpha {100 * D * alpha_beta(net_c, spy)[0]:+.2f}%")
# charged, the order of the two is the same on each measure
assert Hc["total"] > Rc["total"] and Rc["sharpe"] > Hc["sharpe"] and alpha_beta(ew_c, spy)[0] > alpha_beta(net_c, spy)[0]
assert H["total"] > R["total"] and R["sharpe"] > H["sharpe"] and alpha_beta(ew, spy)[0] > alpha_beta(net, spy)[0]

print("\n== not in the post: year by year, the rule (net) and the five held ==")
wins = []
for y, g in net.groupby(net.index.year):
    e = ew.loc[g.index]
    rr, er = (1 + g).prod() - 1, (1 + e).prod() - 1
    wins += [y] if rr > er else []
    p(f"  {y}", f"rule {100 * rr:+6.1f}%  Sharpe {g.mean() / g.std() * np.sqrt(D):5.2f}"
      f"   five held {100 * er:+6.1f}%  Sharpe {e.mean() / e.std() * np.sqrt(D):5.2f}")
p("  years in which the rule returned more than the five held", " ".join(map(str, wins)))

print("\n== step 3: alpha against SPY, for the rule and for the five held ==")
for name, y in (("rule", net), ("five held", ew)):
    a_, b_, se_, r2_ = alpha_beta(y, spy)
    p(f"  {name}: average return a year / beta / R squared", f"{100 * D * y.mean():.2f}% / {b_:.2f} / {r2_:.2f}")
    p(f"  {name}: market's part (beta x SPY's {100 * D * spy.mean():.2f}%) / alpha a year", f"{100 * b_ * D * spy.mean():.2f}% / {100 * D * a_:+.2f}%")
    p(f"  {name}: alpha's standard error a year / t-statistic", f"{100 * D * se_:.2f}% / {a_ / se_:.2f}")

print("\n== step 4: the active return, ticker by ticker (average daily return x 252, percent a year) ==")
contrib = (100 * D * (w * r).mean()).round(2)      # each slice's part of the rule's return before costs
held = (100 * D * (r[T] / len(T)).mean()).round(2)  # each slice if always held
active = (contrib - held).round(2)
for t in T:
    p(f"  {t}: slice held / slice under the rule / active return", f"{held[t]:5.2f} / {contrib[t]:5.2f} / {active[t]:+5.2f}")
p("  sum: five held / rule before costs / active return", f"{held.sum():.2f} / {contrib.sum():.2f} / {active.sum():+.2f}")
cost_y = round(100 * D * (COST * to).mean(), 2)
p("  cost a year / rule after costs", f"{cost_y:.2f} / {contrib.sum() - cost_y:.2f}")
# the two-decimal cells add up to the unrounded totals
assert round(held.sum(), 2) == round(100 * D * ew.mean(), 2) and round(contrib.sum() - cost_y, 2) == round(100 * D * net.mean(), 2)
p("  three parts: SPY / choice of tickers (five held minus SPY) / rule (rule minus five held) / total",
  f"{100 * D * spy.mean():.2f} / {100 * D * (ew.mean() - spy.mean()):.2f} / {100 * D * (net.mean() - ew.mean()):+.2f} / {100 * D * net.mean():.2f}")
p("  NVDA's share of the five held's return / of the rule's return before costs", f"{100 * held['NVDA'] / held.sum():.0f}% / {100 * contrib['NVDA'] / contrib.sum():.0f}%")
others = [t for t in T if t != "NVDA"]
p("  without NVDA (4 tickers, 25% each): rule", fmt(stats(run(others)[0])))
p("  without NVDA: four held", fmt(stats(r[others].mean(axis=1))))

print("\n== step 5: settings chosen on 2021-2023 (Sharpe ratio, net), tested on 2024-2025 ==")
rows, daily = [], {}
for f in range(10, 101, 10):
    for s in range(50, 251, 25):
        if f >= s:
            continue
        n_in, n_out = run(T, f, s, START, "2023-12-31")[0], run(T, f, s, "2024-01-01")[0]
        daily[(f, s)] = n_in
        act = n_in - ew.loc[n_in.index]            # the setting's active return against the five held
        rows.append((f, s, stats(n_in)["sharpe"], stats(n_out)["sharpe"], n_in.mean() / n_in.std() * np.sqrt(len(n_in)), len(n_in),
                     act.mean() / act.std() * np.sqrt(len(act))))
g = pd.DataFrame(rows, columns=["fast", "slow", "sh_in", "sh_out", "t_in", "n_in", "t_act"]).sort_values("sh_in", ascending=False)
p("  settings tried", f"{len(g)}")
print("  five best on 2021-2023, then 50/200:")
g["place_in"], g["place_out"] = g.sh_in.rank(ascending=False).astype(int), g.sh_out.rank(ascending=False).astype(int)
for _, x in pd.concat([g.head(5), g[(g.fast == 50) & (g.slow == 200)]]).iterrows():
    p(f"    {int(x.fast)}/{int(x.slow)}", f"Sharpe 2021-2023 {x.sh_in:5.2f} (place {int(x.place_in)})   2024-2025 {x.sh_out:5.2f} (place {int(x.place_out)})")
e_in, e_out = stats(ew.loc[:"2023-12-31"])["sharpe"], stats(ew.loc["2024-01-01":])["sharpe"]
p("  five held: Sharpe ratio 2021-2023 / 2024-2025", f"{e_in:.2f} / {e_out:.2f}")
p("  settings with a higher Sharpe ratio than the five held: 2021-2023 / 2024-2025", f"{(g.sh_in > e_in).sum()} / {(g.sh_out > e_out).sum()}")
p("  Sharpe ratio on 2024-2025, all settings: lowest / median / highest", f"{g.sh_out.min():.2f} / {g.sh_out.median():.2f} / {g.sh_out.max():.2f}")
p("  correlation between the two Sharpe ratios across the settings", f"{g.sh_in.corr(g.sh_out):+.2f}")
cm = pd.DataFrame(daily).corr().to_numpy()
p("  average correlation between the daily returns of two settings, 2021-2023", f"{cm[np.triu_indices_from(cm, 1)].mean():.2f}")
best = g.iloc[0]
p("  best setting: days in 2021-2023 / years / t-statistic", f"{int(best.n_in)} / {best.n_in / D:.2f} / {best.t_in:.2f}")
n_b = int(best.n_in)
p("  the same t from the Sharpe ratio: Sharpe x root of (days / 252)", f"{best.sh_in:.3f} x sqrt({n_b}/{D}) = {round(best.sh_in, 3) * np.sqrt(n_b / D):.2f}")
ew_in = ew.loc[:"2023-12-31"]
t_ew = ew_in.mean() / ew_in.std() * np.sqrt(len(ew_in))
p("  five held, no rule: days / t-statistic / from its Sharpe ratio", f"{len(ew_in)} / {t_ew:.2f} / {e_in:.3f} x sqrt({len(ew_in)}/{D}) = {round(e_in, 3) * np.sqrt(len(ew_in) / D):.2f}")
p("  best setting: t-statistic of its active return against the five held", f"{best.t_act:+.2f}")
p("  settings with a t-statistic of the active return above zero", f"{(g.t_act > 0).sum()}")
assert len(ew_in) == n_b and round(round(best.sh_in, 3) * np.sqrt(n_b / D), 2) == round(best.t_in, 2)
assert round(round(e_in, 3) * np.sqrt(n_b / D), 2) == round(t_ew, 2)
bar80 = Z.inv_cdf(1 - 0.05 / len(g) / 2)
p("  chance allowed for each of the settings / bar / settings that clear it", f"{0.05 / len(g):.4%} / {bar80:.2f} / {(g.t_in > bar80).sum()}")

print("\n== step 6: the same 50/200 rule on two periods and three sets of tickers (net) ==")
sets = {"all five": T, "the three stocks (NVDA, GS, XOM)": ["NVDA", "GS", "XOM"], "the two funds (SPY, GLD)": ["SPY", "GLD"]}
periods = {"2021-2022": (START, "2022-12-31"), "2023-2025": ("2023-01-01", None)}
for name, ts in sets.items():
    for pn, (a, b) in periods.items():
        sr, se2 = stats(run(ts, start=a, end=b)[0]), stats(r_all[ts].loc[a:b].mean(axis=1))
        p(f"  {name}, {pn}", f"rule Sharpe {sr['sharpe']:5.2f} dd {100 * sr['maxdd']:6.1f}%   held Sharpe {se2['sharpe']:5.2f} dd {100 * se2['maxdd']:6.1f}%")

# ----------------------------------------------------------------- charts ----
cs.apply()
RULE, HELD, SPYL = "50/200 rule, after costs of 0.1%", "benchmark: five tickers kept at 20% each", "SPY held"

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Eight made-up month-end values: the high watermark and the drawdown")
ax.plot(val.index, val, color=cs.MAROON, marker="o", ms=3, label="value of the portfolio (dollars)")
ax.step(hwm.index, hwm, where="post", color=cs.GREY, ls="--", label="high watermark: the highest value so far (dollars)")
cs.note(ax, f"peak, month {peak}: {val[peak]:,.0f}", (peak, val[peak]), (-10, 16))
cs.note(ax, f"low, month {low}: {val[low]:,.0f}, a drawdown of {abs(dd_m[low]):.0%}", (low, val[low]), (-30, -18))
cs.note(ax, f"month {back}: {val[back]:,.0f} again", (back, val[back]), (-14, 28))
ax.set_ylim(8_000, 13_600)
ax.set_xlabel("Month")
ax.set_ylabel("Value of the portfolio (dollars)")
ax.legend()
cs.save(fig, OUT / "made-up-drawdown.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "What 10,000 dollars became, January 2021 to October 2025")
for ser, col, lab in ((ve, cs.BLUE, HELD), (vs, cs.GREY, SPYL), (v, cs.MAROON, RULE)):
    ax.plot(ser.index, 10_000 * ser.values, color=col, label=lab)
for ser, lab in ((ve, "benchmark"), (v, "rule"), (vs, "SPY")):
    cs.note(ax, f"{lab}: {10_000 * ser.iloc[-1]:,.0f}", (ser.index[-1], 10_000 * ser.iloc[-1]), (6, 0))
ax.set_xlim(right=ve.index[-1] + pd.Timedelta(days=400))
ax.set_ylabel("Value of 10,000 dollars (dollars)")
ax.set_xlabel("Date")
ax.legend()
cs.save(fig, OUT / "value.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Drawdown: how far each portfolio was below its high watermark")
for ser, col, lab in ((dde, cs.BLUE, HELD), (dds, cs.GREY, SPYL), (dd, cs.MAROON, RULE)):
    ax.plot(ser.index, 100 * ser.values, color=col, label=lab)
for ser, lab, off in ((dd, "rule", (-40, -16)), (dds, "SPY", (36, -6)), (dde, "benchmark", (-25, -30))):
    d0 = ser.idxmin()
    cs.note(ax, f"{lab}: −{abs(100 * ser[d0]):.1f}%, {d0:%-d %b %Y}", (d0, 100 * ser[d0]), off)
ax.set_ylim(bottom=100 * dds.min() - 7)
ax.set_ylabel("Fall from the high watermark (%)")
ax.set_xlabel("Date")
ax.legend()
try:
    cs.save(fig, OUT / "drawdown.svg")
except OSError as e:
    sys.exit(f"cannot write the chart: {e}")
print(f"\ncharts -> {OUT}")
