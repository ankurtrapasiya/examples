# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "AI in the investment process: a tool inside a process, not the
process".

Part 1 uses made-up round numbers for a few well-known names, so every number can be redone by
hand: a backtest position that live trading cannot hold, a model's forecast as a sum, six months
of picks, the same picks with a position limit, a switch-off rule, and the chance that six
months mislead.
Part 2 runs one model on the blog data (SPY, NVDA, GS, XOM, GLD). The model is a linear
regression that forecasts each ticker's return over the 21 trading days after the trade, from
seven price features known the day before the trade. Its forecasts then go through three
processes:
  A. all the money in the ticker with the highest forecast
  B. at most 40% in that ticker, the other 60% in SPY
  C. as B, and SPY only while the picks lagged in 4 or more of the last 6 finished months
Run:  uv run examples/ai-in-the-investment-process/model_inside_process.py
"""
import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("ai-in-the-investment-process")
MONTH = 21            # trading days a position is held, and the forecast horizon
CAP = 0.40            # position limit: the most the model's pick may hold
LOOKBACK, BAD = 6, 4  # switch-off rule: the pick lagged in BAD of the last LOOKBACK finished months
COST = 0.001          # cost rate: 0.1% of the dollars traded
START = "2021-01-01"  # first trade: the model needs about a year of answers to learn from


def p(label, value):
    print(f"{label:<78} {value}")


def growth(r):
    return (1 + r).prod() - 1


# ------------------------------------------------- part 1: made-up numbers ----
print("== made-up: a backtest position that live trading cannot hold ==")
ret = pd.Series({"MSFT": 0.02, "small company": 0.10})
w_back = pd.Series({"MSFT": 0.70, "small company": 0.30})
w_live = pd.Series({"MSFT": 0.90, "small company": 0.10})     # only a third of the small position can be bought
back, live = (w_back * ret).sum(), (w_live * ret).sum()
for name in ret.index:
    p(f"{name}: return / weight in the backtest / weight live / their products",
      f"{ret[name]:+.0%} / {w_back[name]:.0%} / {w_live[name]:.0%} / {w_back[name] * ret[name]:.1%} / {w_live[name] * ret[name]:.1%}")
p("return of the month: backtest / live / implementation gap in points",
  f"{back:+.1%} / {live:+.1%} / {100 * (back - live):.1f}")
assert np.isclose(back, 0.044) and np.isclose(live, 0.028)

print("\n== made-up: a model's forecast is a sum ==")
b0 = 1.0                                                      # % forecast for an average stock
b = pd.Series({"last month's return": 0.5, "volatility": 1.5})   # % per one standard deviation
z = pd.DataFrame({"last month's return": [-2.0, 0.0, 2.0], "volatility": [2.0, 0.0, -2.0]},
                 index=["NFLX", "JPM", "KO"])                 # standardised features
fc = b0 + z @ b
for t in z.index:
    p(f"{t}: z of last month's return / z of volatility / forecast",
      f"{z.loc[t].iloc[0]:+.1f} / {z.loc[t].iloc[1]:+.1f} / {b0:.1f} + {b.iloc[0] * z.loc[t].iloc[0]:+.1f} + {b.iloc[1] * z.loc[t].iloc[1]:+.1f} = {fc[t]:+.1f}%")
p("pick / the stock with the highest volatility", f"{fc.idxmax()} / {z['volatility'].idxmax()}")

print("\n== made-up: six months of picks, then a seventh ==")
rets = pd.DataFrame({"NFLX": [9, -6, 4, -20, 3, -5, -10], "JPM": [3, 2, 5, -4, -1, 1, -1],
                     "KO": [0, 1, 0, -3, 1, 1, 2]}, index=range(1, 8)) / 100
picks = pd.Series(["NFLX", "NFLX", "JPM", "NFLX", "JPM", "NFLX", "NFLX"], index=rets.index)
fund = pd.Series([3, 0, 2, -5, 1, 0, -2], index=rets.index) / 100        # an index fund
pick_ret = pd.Series([rets.loc[m, picks[m]] for m in rets.index], index=rets.index)
avg = rets.mean(axis=1)
won = pick_ret > avg
proc_a, proc_b = pick_ret, CAP * pick_ret + (1 - CAP) * fund
for m in rets.index:
    p(f"month {m}: pick / its return / average of the three / beat it / fund / A / B",
      f"{picks[m]} / {pick_ret[m]:+.0%} / {avg[m]:+.0%} / {'yes' if won[m] else 'no'} / {fund[m]:+.0%} / {proc_a[m]:+.1%} / {proc_b[m]:+.1%}")
six = rets.index[:6]
p("months 1 to 6: the pick beat the average in / lagged in", f"{won[six].sum()} / {(~won[six]).sum()}")
p("month 4, process B: 0.4 x pick + 0.6 x fund",
  f"{CAP * pick_ret[4]:+.1%} + {(1 - CAP) * fund[4]:+.1%} = {proc_b[4]:+.1%}")
p("month 1, process B: 0.4 x pick + 0.6 x fund",
  f"{CAP * pick_ret[1]:+.1%} + {(1 - CAP) * fund[1]:+.1%} = {proc_b[1]:+.1%}")
p("the limit in month 1 (cost) and in month 4 (saved), in points",
  f"{100 * (proc_a[1] - proc_b[1]):.1f} / {100 * (proc_b[4] - proc_a[4]):.1f}")
p("months 1 to 6, growth: A / B / the fund / the three stocks in equal parts",
  f"{growth(proc_a[six]):+.1%} / {growth(proc_b[six]):+.1%} / {growth(fund[six]):+.1%} / {growth(avg[six]):+.1%}")
switch_off = (~won[six]).sum() >= BAD
p(f"switch-off rule ({BAD} or more lagging months of the last {LOOKBACK}): model off in month 7?", "yes" if switch_off else "no")
p("month 7: A / B / C (the fund only)", f"{proc_a[7]:+.1%} / {proc_b[7]:+.1%} / {fund[7]:+.1%}")
assert np.isclose(proc_b[4], -0.11) and np.isclose(proc_b[1], 0.054) and switch_off


def chance(k, q, n=LOOKBACK):
    """Chance of exactly k good months out of n when each month is good with chance q, months independent."""
    return comb(n, k) * q ** k * (1 - q) ** (n - k)


print("\n== made-up: can six months tell a model with skill from one with none? ==")
ks = range(LOOKBACK + 1)
no_skill, skill = [chance(k, 0.5) for k in ks], [chance(k, 0.6) for k in ks]
for k in ks:
    p(f"{k} good months of 6: records (of 64) / chance at 50% a month / chance at 60% a month",
      f"{comb(LOOKBACK, k)} / {no_skill[k]:.2%} / {skill[k]:.2%}")
few = LOOKBACK - BAD                                         # 2 or fewer good months = 4 or more lagging
p(f"{few} or fewer good months: records / chance at 50% / chance at 60%",
  f"{sum(comb(LOOKBACK, k) for k in range(few + 1))} / {sum(no_skill[:few + 1]):.1%} / {sum(skill[:few + 1]):.1%}")
p("chance the rule leaves the 50% model switched on", f"{1 - sum(no_skill[:few + 1]):.1%}")
p("the three terms at 60%: 0, 1 and 2 good months", " + ".join(f"{v:.4f}" for v in skill[:few + 1]) + f" = {sum(skill[:few + 1]):.4f}")
p("how many times as likely is such a record with no skill as with skill", f"{sum(no_skill[:few + 1]) / sum(skill[:few + 1]):.1f}")
assert np.isclose(sum(no_skill), 1) and np.isclose(sum(skill), 1)
assert np.isclose(sum(round(v, 4) for v in skill[:few + 1]), 0.1792)

# ------------------------------------------------------- part 2: real data ----
try:
    px = md.prices()
    X_all = md.features(horizon=MONTH)[md.FEATURES]        # one row per (date, ticker), from prices up to that close
except (OSError, KeyError) as e:
    sys.exit(f"cannot read the prices file data/prices.csv: {e}")
T = md.TICKERS
day_no = {d: i for i, d in enumerate(px.index)}
feat_no = np.array([day_no[d] for d in X_all.index.get_level_values("date")])
# the answer of a feature row of day s: the return from the close of s+1 to the close of s+22
y_wide = px.shift(-(MONTH + 1)) / px.shift(-1) - 1
y_all = pd.Series([y_wide.at[d, t] for d, t in X_all.index], index=X_all.index)
first = px.index.searchsorted(pd.Timestamp(START))
trade_no = list(range(first, len(px) - MONTH, MONTH))      # every 21-day hold ends inside the file
# a month ends at the next trade day, so month j is finished before the decision day of month j+2
assert all(trade_no[j] + MONTH <= trade_no[j + 2] - 1 for j in range(len(trade_no) - 2))


def features_of_last_day(part):
    """The seven features of the last day of `part`, from `part` alone (a check against look-ahead)."""
    r = part.pct_change()
    sma = part.rolling(20).mean()
    f = {"ret_1d": r, "ret_5d": part / part.shift(5) - 1, "ret_20d": part / part.shift(20) - 1,
         "vol_5d": r.rolling(5).std(), "vol_20d": r.rolling(20).std(), "sma_ratio": part / sma - 1,
         "bollinger": (part - sma) / (2 * part.rolling(20).std())}
    return pd.DataFrame({k: v.iloc[-1] for k, v in f.items()})


fore, betas, n_train, vol_rank = [], [], [], []
for i in trade_no:
    dec = px.index[i - 1]                                  # decision day: the day before the trade
    train = feat_no + MONTH + 1 <= i - 1                   # rows whose answer is complete by the decision day
    Xtr, ytr = X_all[train], y_all[train]
    assert ytr.notna().all() and px.index[feat_no[train].max() + MONTH + 1] <= dec
    mu, sd = Xtr.mean(), Xtr.std()                         # standardise with the training rows only
    A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    beta = np.linalg.lstsq(A, ytr.to_numpy(), rcond=None)[0]   # least squares, numpy's solver
    x = X_all.xs(dec, level="date").loc[T]
    assert np.allclose(x, features_of_last_day(px.loc[:dec, T])[md.FEATURES].loc[T])   # no price after dec is used
    fore.append(beta[0] + ((x - mu) / sd).to_numpy() @ beta[1:])
    betas.append(beta[1:]); n_train.append(int(train.sum())); vol_rank.append(x["vol_20d"].idxmax())
days = px.index[trade_no]
F = pd.DataFrame(fore, index=days, columns=T)                      # forecasts, one row per month
R = (px.shift(-MONTH) / px - 1).loc[days, T]                       # what each ticker returned in the month
B = pd.DataFrame(betas, index=days, columns=md.FEATURES) * 100     # coefficients, % per one standard deviation
pick = F.idxmax(axis=1)
beat = np.array([R.loc[d, pick[d]] > R.loc[d].mean() for d in days])
n = len(days)

p("\nprices: days / first day / last day", f"{len(px)} / {px.index[0]:%-d %B %Y} / {px.index[-1]:%-d %B %Y}")
print("\n== step 1: the model ==")
p("months / first trade day / last trade day / end of the last month",
  f"{n} / {days[0]:%-d %B %Y} / {days[-1]:%-d %B %Y} / {px.index[trade_no[-1] + MONTH]:%-d %B %Y}")
p("first month: decision day / newest training row / the day its answer ends",
  f"{px.index[trade_no[0] - 1]:%-d %B %Y} / {px.index[trade_no[0] - MONTH - 2]:%-d %B %Y} / {px.index[trade_no[0] - 1]:%-d %B %Y}")
p("training rows: first fit / last fit", f"{n_train[0]:,} / {n_train[-1]:,}")

print("\n== step 2: the forecasts before any process ==")
p("months the pick beat the average of the five tickers", f"{beat.sum()} of {n} ({beat.mean():.1%})")
p("months each ticker was the pick", ", ".join(f"{t} {c}" for t, c in pick.value_counts().items()))
p("months as the pick for each of five equal tickers", f"{n / len(T):.1f}")
above = R.gt(R.mean(axis=1), axis=0)                       # each ticker, each month: above the average of the five?
p("share of ticker-months above the average of the five tickers", f"{above.to_numpy().mean():.1%}")
p("good months of each ticker held every month", ", ".join(f"{t} {above[t].sum()}" for t in T))
ic = F.rank(axis=1).corrwith(R.rank(axis=1), axis=1)       # rank correlation of forecasts and returns, by month
p("information coefficient: average over the months / months above zero", f"{ic.mean():+.3f} / {(ic > 0).sum()} of {n}")

print("\n== step 3: what the model learned ==")
print("  coefficients of the last fit (% over 21 days, per one standard deviation of the feature):")
for name in md.FEATURES:
    p(f"    {name}", f"{B.iloc[-1][name]:+.2f}")
top = B.abs().idxmax(axis=1)
p("fits in which each feature had the largest coefficient", ", ".join(f"{k} {v}" for k, v in top.value_counts().items()))
p("fits in which the coefficient of vol_20d was above zero", f"{(B['vol_20d'] > 0).sum()} of {n}")
p("coefficient of vol_20d: lowest / highest over the fits", f"{B['vol_20d'].min():+.2f} / {B['vol_20d'].max():+.2f}")
vol_rank = pd.Series(vol_rank, index=days)
p("months the pick was the most volatile ticker (20 days)", f"{(vol_rank == pick).sum()} of {n}")
p("months NVDA was the most volatile ticker", f"{(vol_rank == 'NVDA').sum()} of {n}")
p("good months of the most volatile ticker held each month", f"{sum(above.at[d, vol_rank[d]] for d in days)} of {n}")


# --- three processes -----------------------------------------------------------
def weights(process, bad=BAD):
    """Target weights at each trade day, and the months process C had the model switched off."""
    W = pd.DataFrame(0.0, index=days, columns=T)
    off = np.zeros(n, bool)
    for i, d in enumerate(days):
        if process == "A":
            W.loc[d, pick[d]] = 1.0
            continue
        done = beat[max(0, i - 1 - LOOKBACK):max(0, i - 1)]    # the newest month is not finished on the decision day
        off[i] = process == "C" and len(done) == LOOKBACK and (~done).sum() >= bad
        W.loc[d, "SPY"] = 1.0 if off[i] else 1 - CAP
        if not off[i]:
            W.loc[d, pick[d]] += CAP
    return W, off


def run(W):
    """Monthly returns after costs: every trade pays COST on the dollars traded."""
    gross = (W * R).sum(axis=1)
    drift = (W * (1 + R)).div(1 + gross, axis=0).shift(1)     # last month's weights after its returns
    drift.iloc[0] = 0.0                                       # the first month starts from cash
    traded = (W - drift).abs().sum(axis=1)                    # dollars traded, as a share of the portfolio
    return gross - COST * traded, traded


def stats(r):
    g = (1 + r).cumprod()
    dd = (g / g.cummax().clip(lower=1) - 1).min()             # from the start value or a later high
    return g.iloc[-1] - 1, r.min(), dd


def only(t):
    W = pd.DataFrame(0.0, index=days, columns=T)
    W[t] = 1.0
    return W


NAMES = {"A": "A. All in the pick", "B": "B. Pick at most 40%, the rest in SPY",
         "C": "C. As B, with the switch-off rule"}
res, trd, offs, Ws = {}, {}, {}, {}
res["SPY, bought once"], trd["SPY, bought once"] = run(only("SPY"))
res["The five tickers at 20% each"], trd["The five tickers at 20% each"] = run(pd.DataFrame(0.2, index=days, columns=T))
res["NVDA, bought once"], trd["NVDA, bought once"] = run(only("NVDA"))
W_fixed = pd.DataFrame(0.0, index=days, columns=T)            # process B's weights with NVDA always in the pick's place
W_fixed["NVDA"], W_fixed["SPY"] = CAP, 1 - CAP
res["40% NVDA and 60% SPY, no forecast"], trd["40% NVDA and 60% SPY, no forecast"] = run(W_fixed)
for k, name in NAMES.items():
    Ws[k], offs[k] = weights(k)
    res[name], trd[name] = run(Ws[k])
rA, rB, rC, rS = res[NAMES["A"]], res[NAMES["B"]], res[NAMES["C"]], res["SPY, bought once"]
offC = offs["C"]

print("\n== step 4: three processes ==")
print(f"  {'portfolio':<44} {'growth':>10} {'worst month':>12} {'max drawdown':>13} {'cost paid':>10}")
for name, r in res.items():
    g, worst_m, dd = stats(r)
    print(f"  {name:<44} {g:>+10.1%} {r.min():>+12.1%} {dd:>+13.1%} {COST * trd[name].sum():>10.2%}")
for name, r in res.items():
    p(f"  worst month of {name}", f"from {r.idxmin():%-d %B %Y}: {r.min():+.1%}")
p("value of 10,000 dollars at the end: SPY / five at 20% / NVDA / 40% NVDA and 60% SPY / A / B / C",
  " / ".join(f"{10_000 * (1 + growth(r)):,.0f}" for r in res.values()))
p("months the model's pick was held: A / B / C", f"{n} / {n} / {n - offC.sum()}")
p("months C had the model switched off, by year",
  ", ".join(f"{y}: {c}" for y, c in pd.Series(days[offC].year).value_counts().sort_index().items()) + f" (total {offC.sum()})")
p("months the pick was not SPY, so B held two tickers", f"{(pick != 'SPY').sum()} of {n}")
p("A's growth as a share of NVDA's growth", f"{growth(rA) / growth(res['NVDA, bought once']):.0%}")
gA = (1 + rA).cumprod()
low = (gA / gA.cummax() - 1).idxmin()
p("A's maximum drawdown: the month its high was reached ends / the month its low was reached ends",
  f"{px.index[day_no[gA[:low].idxmax()] + MONTH]:%-d %B %Y} / {px.index[day_no[low] + MONTH]:%-d %B %Y}")
p("first month C had the model off / last month of 2022 it was off",
  f"from {days[offC][0]:%-d %B %Y} / from {days[offC & (days.year == 2022)][-1]:%-d %B %Y}")

print("\n== step 5: one month by hand ==")
w = rA.idxmin()
p(f"A's worst month starts {w:%-d %B %Y}: pick / decision day / end", f"{pick[w]} / {px.index[day_no[w] - 1]:%-d %B %Y} / {px.index[day_no[w] + MONTH]:%-d %B %Y}")
p("that month: the pick's return / SPY's return", f"{R.loc[w, pick[w]]:+.2%} / {R.loc[w, 'SPY']:+.2%}")
p("that month: dollars traded as a share of the portfolio, A / B / C", " / ".join(f"{trd[NAMES[k]][w]:.2%}" for k in "ABC"))
p("that month: cost, A / B / C", " / ".join(f"{COST * trd[NAMES[k]][w]:.3%}" for k in "ABC"))
p("that month after costs: A / B / C / SPY", " / ".join(f"{r[w]:+.2%}" for r in (rA, rB, rC, rS)))
p("was the model switched off in C that month", "yes" if offC[days.get_loc(w)] else "no")
b_hand = CAP * round(100 * R.loc[w, pick[w]], 2) + (1 - CAP) * round(100 * R.loc[w, "SPY"], 2)
p("B by hand, before costs: 0.4 x pick + 0.6 x SPY", f"{CAP * round(100 * R.loc[w, pick[w]], 2):+.3f} {(1 - CAP) * round(100 * R.loc[w, 'SPY'], 2):+.3f} = {b_hand:+.3f}%")
assert abs(b_hand - 100 * COST * trd[NAMES["B"]][w] - 100 * rB[w]) < 0.006      # the sum redoes from the digits shown
wc = rC.idxmin()
p(f"C's worst month starts {wc:%-d %B %Y}: pick / its return / SPY / model switched off",
  f"{pick[wc]} / {R.loc[wc, pick[wc]]:+.2%} / {R.loc[wc, 'SPY']:+.2%} / {'yes' if offC[days.get_loc(wc)] else 'no'}")

print("\n== step 6: the switch-off rule with other settings ==")
for bad in (3, 4, 5):
    Wc, off = weights("C", bad)
    g, worst_m, dd = stats(run(Wc)[0])
    p(f"  off after {bad} lagging months of {LOOKBACK}: months off / growth / its difference from B in points / max drawdown",
      f"{off.sum()} / {g:+.1%} / {100 * (g - growth(rB)):+.1f} / {dd:+.1%}")
gB, gC = growth(rB), growth(rC)
p("B to C, change in growth in percentage points", f"{100 * (gC - gB):+.1f}")
p("average month in the months C had the model off, after costs: process A / process C", f"{rA[offC].mean():+.3%} / {rC[offC].mean():+.3%}")
p("in those months, lowest and highest month after costs: process A / process C",
  f"{rA[offC].min():+.1%} and {rA[offC].max():+.1%} / {rC[offC].min():+.1%} and {rC[offC].max():+.1%}")
p("lowest value of 10,000 dollars in process A", f"{10_000 * gA.min():,.0f} at the end of the month from {gA.idxmin():%-d %B %Y}")
p("worst month, two decimals: B / C", f"{rB.min():+.2%} / {rC.min():+.2%}")
p("months the pick beat the average while C had the model off", f"{beat[offC].sum()} of {offC.sum()}")

# --- charts --------------------------------------------------------------------
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.2))
k_arr, width = np.arange(LOOKBACK + 1), 0.38
ax.bar(k_arr - width / 2, 100 * np.array(no_skill), width, color=cs.BLUE, label="model with no skill: each month good with chance 50%")
ax.bar(k_arr + width / 2, 100 * np.array(skill), width, color=cs.MAROON, label="model with skill: each month good with chance 60%")
ax.axvspan(-0.5, few + 0.5, color=cs.GREY, alpha=0.18, lw=0)
ax.text(1.0, 100 * max(no_skill) * 1.05, f"{few} or fewer good months\n"
        f"no skill {sum(no_skill[:few + 1]):.1%}, skill {sum(skill[:few + 1]):.1%}", ha="center", va="bottom", fontsize=9).set_gid("chart-note")
ax.set_ylim(0, 100 * max(no_skill) * 1.3)
ax.set_xticks(k_arr)
ax.set_xlabel("Months out of 6 in which the pick beat the average (count)")
ax.set_ylabel("Chance of that count (%)")
ax.legend(); cs.title(ax, "Chance of each count of good months in six, for two made-up models")
cs.save(fig, OUT / "six_months.svg")

fig, ax = plt.subplots(figsize=(8, 4.6))
cols = {"SPY, bought once": (cs.GREY, "--"), "The five tickers at 20% each": (cs.GREEN, "--"), "NVDA, bought once": (cs.AMBER, "--"),
        NAMES["A"]: (cs.MAROON, "-"), NAMES["B"]: (cs.BLUE, "-"), NAMES["C"]: (cs.PURPLE, "-")}
ends = px.index[[i + MONTH for i in trade_no]]                  # the day each month ends
x_days = days[:1].append(ends)
val = {name: pd.Series(np.r_[10_000, 10_000 * (1 + r).cumprod()], index=x_days) for name, r in res.items()}
for name in cols:                                               # the 40% NVDA portfolio is in the table only
    ax.plot(val[name].index, val[name], color=cols[name][0], ls=cols[name][1], label=name)
for j, i in enumerate(np.flatnonzero(offC)):                    # the months C held SPY only
    ax.axvspan(days[i], ends[i], color=cs.GREY, alpha=0.18, lw=0, label="_" if j else "months C held SPY only")
ax.set_yscale("log")
ax.set_yticks([5_000, 10_000, 20_000, 50_000, 100_000])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.minorticks_off()
ax.set_xlabel("Date (the end of each 21-day month)")
ax.set_ylabel(f"Value of 10,000 dollars put in on {days[0]:%-d %b %Y} (dollars, log scale)")
vA, vC = val[NAMES["A"]], val[NAMES["C"]]
w_end = px.index[day_no[w] + MONTH]
ax.set_ylim(bottom=0.6 * min(v.min() for v in val.values()))
cs.note(ax, f"A's worst month, from {w:%-d %b %Y}: " + f"{rA[w]:+.1%}".replace("-", "−"), (w_end, vA[w_end]), (10, -34))
cs.note(ax, f"A grew {growth(rA):+,.1%}", (x_days[-1], vA.iloc[-1]), (-24, 22))
cs.note(ax, f"C grew {growth(rC):+,.1%}", (x_days[-1], vC.iloc[-1]), (-36, -50))
ax.legend(); cs.title(ax, "The same forecasts through three processes, 2021 to 2025")
cs.save(fig, OUT / "processes.svg")
