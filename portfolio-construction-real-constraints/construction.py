# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Portfolio construction: the frontier meets the real constraints".

Arithmetic only, no optimiser and no search over weights.
Part 1 uses made-up forecasts and volatilities for four well-known names, so every number can be
redone by hand: three sizing rules, active weights against a made-up index, the volatility of a
mix, a position limit, turnover, and what a changed forecast does to each rule.
Part 2 builds three named portfolios of the blog's five tickers once a year (equal weight, last
year's best performer, and the same with a 40% position limit) and measures each one.
Blog data: SPY, NVDA, GS, XOM, GLD, 2020-2025.
Run:  uv run examples/portfolio-construction-real-constraints/construction.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("portfolio-construction-real-constraints")
COST = 0.001                                                   # cost rate: 0.1% of the dollars traded


def p(label, value):
    print(f"{label:<70} {value}")


def pct(w, d=2):
    return "  ".join(f"{t} {100 * x:.{d}f}%" for t, x in w.items())


def cap(w, limit):
    """Cut every weight above the limit down to the limit; pass the excess, in equal parts, to the
    weights still below the limit; repeat while any weight is above the limit."""
    w = w.astype(float).copy()
    assert limit * len(w) >= w.sum() - 1e-12, "the limit is too low for this many positions"
    while (w > limit + 1e-12).any():
        over = w > limit
        excess = (w[over] - limit).sum()
        w[over] = limit
        under = w < limit - 1e-12
        w[under] += excess / under.sum()
    return w


def turnover(target, current):
    """Dollars traded divided by the value of the portfolio: the sum of the weight changes."""
    return (target - current).abs().sum()


def risk_share(w, cov):
    """Each position's part of the portfolio's variance; the parts add up to 1."""
    return w * (cov @ w) / (w @ cov @ w)


# ------------------------------------------------- part 1: made-up numbers ----
NAMES = ["TSLA", "JPM", "WMT", "CVX"]
forecast = pd.Series([0.08, 0.06, 0.04, 0.02], index=NAMES)     # forecast return for next year, made up
vol = pd.Series([0.60, 0.30, 0.15, 0.20], index=NAMES)          # volatility a year, made up

print("== made-up: weights are shares of the portfolio's dollars ==")
dollars = pd.Series([40_000, 30_000, 20_000, 10_000], index=NAMES)
w0 = dollars / dollars.sum()
year = pd.Series([0.20, 0.10, 0.05, -0.10], index=NAMES)        # one made-up year of returns
p("dollars", "  ".join(f"{t} ${v:,.0f}" for t, v in dollars.items()))
p("weights", pct(w0, 0))
p("weight x return, in percentage points", "  ".join(f"{t} {100 * x:+.1f}" for t, x in (w0 * year).items()))
p("portfolio return = sum of weight x return", f"{w0 @ year:+.1%}")
after = dollars * (1 + year)
drift = after / after.sum()
p("dollars after the year / total", "  ".join(f"{t} ${v:,.0f}" for t, v in after.items()) + f" / ${after.sum():,.0f}")
p("weights after the year (no trade)", pct(drift))

print("\n== made-up: three sizing rules on the same forecasts ==")
p("forecasts", pct(forecast, 0))
p("volatilities", pct(vol, 0))
w_equal = pd.Series(1 / len(NAMES), index=NAMES)
w_fore = forecast / forecast.sum()
w_risk = (1 / vol) / (1 / vol).sum()
for name, w in [("equal weight", w_equal), ("weight by forecast", w_fore), ("weight by risk (1 / volatility)", w_risk)]:
    p(name, pct(w, 0))
p("sum of the forecasts", f"{forecast.sum():.0%}")
p("1 / volatility for each stock, and the sum", "  ".join(f"{t} {x:.3f}" for t, x in (1 / vol).items()) + f"  sum {(1 / vol).sum():.3f}")
p("weight by risk: weight x volatility for each stock", pct(w_risk * vol, 1))
p("forecast return of each portfolio (sum of weight x forecast)", "  ".join(f"{n} {w @ forecast:.2%}" for n, w in [("equal", w_equal), ("by forecast", w_fore), ("by risk", w_risk)]))

print("\n== made-up: against a benchmark ==")
index = pd.Series([0.20, 0.30, 0.30, 0.20], index=NAMES)        # the made-up index
active_w = w_fore - index
p("index weights", pct(index, 0))
p("active weights of the by-forecast portfolio", "  ".join(f"{t} {100 * x:+.0f}" for t, x in active_w.items()))
p("sum of the active weights", f"{abs(active_w.sum()):.0f}")
p("active share = half the sum of the absolute active weights", f"{0.5 * active_w.abs().sum():.0%}")
five = pd.DataFrame({"portfolio": [12.0, -4.0, 9.0, 15.0, 3.0], "benchmark": [10.0, -5.0, 10.0, 11.0, 4.0]}, index=[1, 2, 3, 4, 5])
five["active"] = five["portfolio"] - five["benchmark"]
print(five.to_string())
ar5, te5 = five["active"].mean(), five["active"].std()
p("average active return (% a year)", f"{ar5:.1f}")
p("sum of squared distances from that average / divided by 4", f"{((five['active'] - ar5) ** 2).sum():.1f} / {five['active'].var():.2f}")
p("tracking error = standard deviation of the active returns", f"{te5:.4f}")
p("information ratio = average active return / tracking error", f"{ar5 / te5:.4f}")
p("volatility of the portfolio / of the benchmark / difference", f"{five['portfolio'].std():.3f} / {five['benchmark'].std():.3f} / {five['portfolio'].std() - five['benchmark'].std():.3f}")

print("\n== made-up: volatility of an equal-weight portfolio, every stock at 30% ==")
SIG = 0.30


def mix_vol(n, rho):
    """Equal weights, n stocks, each with volatility SIG, every pair with correlation rho."""
    return SIG * np.sqrt((1 + rho * (n - 1)) / n)


for rho in [0.0, 0.5, 1.0]:
    p(f"correlation {rho}: 1, 4, 20, 40 stocks", "  ".join(f"{mix_vol(n, rho):.2%}" for n in [1, 4, 20, 40]))
p("correlation 0.5, 4 stocks: (1 + 0.5 x 3) / 4, its square root", f"{(1 + 0.5 * 3) / 4:.4f}, {np.sqrt((1 + 0.5 * 3) / 4):.4f}")
p("floor with very many stocks at correlation 0.5: 30% x sqrt(0.5)", f"{SIG * np.sqrt(0.5):.2%}")

print("\n== made-up: where the risk of two positions comes from (correlation 0.2) ==")
pair = ["TSLA", "WMT"]
c = 0.2 * vol["TSLA"] * vol["WMT"]
cov2 = pd.DataFrame([[vol["TSLA"] ** 2, c], [c, vol["WMT"] ** 2]], index=pair, columns=pair)
for label, w in [("half and half", pd.Series([0.5, 0.5], index=pair)), ("weight by risk", (1 / vol[pair]) / (1 / vol[pair]).sum())]:
    var = w @ cov2 @ w
    own = w ** 2 * np.diag(cov2)
    shared = 2 * w.iloc[0] * w.iloc[1] * c
    p(f"{label}: weights", pct(w, 0))
    p("  own variance terms / shared covariance term, half of it / variance", f"{own['TSLA']:.6f} + {own['WMT']:.6f} / {shared:.6f}, {shared / 2:.6f} / {var:.6f}")
    p("  volatility of the mix", f"{np.sqrt(var):.2%}")
    p("  share of the variance", pct(risk_share(w, cov2), 1))

print("\n== made-up: limits ==")
LIMIT = 0.30
w_cap = cap(w_fore, LIMIT)
p("weight by forecast", pct(w_fore, 0))
p(f"with a position limit of {LIMIT:.0%}", pct(w_cap, 0))
p("excess cut from TSLA / stocks below the limit that share it", f"{w_fore['TSLA'] - LIMIT:.0%} / {(w_fore < LIMIT).sum()}")
p("forecast return before / after the limit", f"{w_fore @ forecast:.2%} / {w_cap @ forecast:.2%}")
p("TSLA falls 50%: points lost by the portfolio before / after", f"{0.5 * w_fore['TSLA']:.0%} / {0.5 * w_cap['TSLA']:.0%}")
p("limit of 20% on four stocks: 4 x 20%", f"{4 * 0.20:.0%}")
own_money, borrowed = 100_000, 50_000
p("leverage: $100,000 own + $50,000 borrowed, stocks fall 10%: loss / of own money", f"${0.10 * (own_money + borrowed):,.0f} / {0.10 * (own_money + borrowed) / own_money:.0%}")
p("sum of the weights with that loan", f"{(own_money + borrowed) / own_money:.0%}")
fund, adv = 10_000_000, 20_000_000
p("liquidity: 30% of a $10,000,000 portfolio", f"${LIMIT * fund:,.0f}")
p("1% of a day's $20,000,000 volume / orders needed", f"${0.01 * adv:,.0f} / {LIMIT * fund / (0.01 * adv):.0f}")

print("\n== made-up: turnover ==")
value = after.sum()
back = (w_fore - drift) * value
p("trades back to 40/30/20/10 after the year", "  ".join(f"{t} {v:+,.0f}" for t, v in back.items()))
p("dollars traded / turnover / cost at 0.1%", f"${back.abs().sum():,.0f} / {turnover(w_fore, drift):.2%} / ${COST * back.abs().sum():,.2f}")
switch = (w_risk - drift) * value
p("trades to switch to weight by risk", "  ".join(f"{t} {v:+,.0f}" for t, v in switch.items()))
p("dollars traded / turnover / cost at 0.1%", f"${switch.abs().sum():,.0f} / {turnover(w_risk, drift):.2%} / ${COST * switch.abs().sum():,.2f}")

print("\n== made-up: TSLA's forecast is 6% instead of 8% ==")
f2 = forecast.copy()
f2["TSLA"] = 0.06
w_fore2 = f2 / f2.sum()
w_cap2 = cap(w_fore2, LIMIT)
for name, a, b in [("equal weight", w_equal, w_equal), ("weight by forecast", w_fore, w_fore2), ("weight by forecast, 30% limit", w_cap, w_cap2)]:
    p(f"{name}: before", pct(a))
    p(f"{name}: after / turnover", f"{pct(b)} / {turnover(b, a):.2%}")

# ------------------------------------------------------- part 2: real data ----
T = md.TICKERS
px = md.prices()
p("\nfirst / last day of prices", f"{px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")

print("\n== return of each ticker in each year (2020 from 2 January, 2025 to 31 October), percent ==")
year_end = px.groupby(px.index.year).last()
year_end.loc[2019] = px.iloc[0]                                 # the first price stands in for the end of 2019
year_end = year_end.sort_index()
yearly = year_end.pct_change().dropna()
print((100 * yearly).round(1).to_string())
best = yearly.idxmax(axis=1)
worst = yearly.idxmin(axis=1)
p("best performer of each year", "  ".join(f"{y} {t}" for y, t in best.items()))
p("worst performer of each year", "  ".join(f"{y} {t}" for y, t in worst.items()))
YEARS = range(2021, 2026)
p("ticker held by 'last year's best' in each year", "  ".join(f"{y} {best[y - 1]}" for y in YEARS))
p("years in which last year's best was the best again / was the worst", f"{sum(best[y - 1] == best[y] for y in YEARS)} / {sum(best[y - 1] == worst[y] for y in YEARS)} of {len(YEARS)}")

print("\n== three portfolios, weights set at each year end and held for the next year ==")
LIMIT5 = 0.40
RULES = {
    "equal weight": lambda b: pd.Series(1 / len(T), index=T),
    "last year's best": lambda b: pd.Series({t: float(t == b) for t in T}),
    "last year's best, 40% limit": lambda b: cap(pd.Series({t: float(t == b) for t in T}), LIMIT5),
}
p("the capped weights when NVDA was last year's best", pct(RULES["last year's best, 40% limit"]("NVDA"), 0))
spy = px["SPY"].pct_change()
cov = px.pct_change().loc["2021":].cov() * 252                   # yearly covariance of daily returns, 2021-2025
res, paths = {}, {}
for name, rule in RULES.items():
    value, values, rets, turns, held = 1.0, [], {}, {}, None
    for y in YEARS:
        w = rule(best[y - 1])                                    # decided on the last trading day of year y - 1
        rel = px[px.index.year == y] / year_end.loc[y - 1]       # each ticker's price over its price at that close
        path = (rel * w).sum(axis=1)                             # value of 1 dollar, weights left to drift
        turns[y] = turnover(w, held) if held is not None else 1.0
        held = rel.iloc[-1] * w / path.iloc[-1]                  # the weights the year ends with
        rets[y] = path.iloc[-1] - 1
        values.append(value * path)
        value *= path.iloc[-1]
    v = pd.concat([pd.Series([1.0], index=[px[px.index.year == 2020].index[-1]]), pd.concat(values)])
    r = v.pct_change().dropna()
    act = r - spy.loc[r.index]
    net = np.prod([(1 + rets[y]) * (1 - COST * turns[y]) for y in YEARS])
    res[name] = dict(rets=rets, turns=turns, total=value - 1, net=net - 1, vol=r.std() * np.sqrt(252),
                     ar=252 * act.mean(), te=np.sqrt(252) * act.std())
    paths[name] = v
    p(f"{name}: return by year", "  ".join(f"{y} {x:+.1%}" for y, x in rets.items()))
    p("  $1 became / total return / worst year", f"${value:.2f} / {value - 1:+.1%} / {min(rets.values()):+.1%}")
    p("  volatility a year (daily returns)", f"{res[name]['vol']:.1%}")
    ar, te = res[name]["ar"], res[name]["te"]
    p("  active return a year / tracking error a year / information ratio", f"{ar:+.2%} / {te:.2%} / {ar / te:.2f}")
    assert round(round(100 * ar, 2) / round(100 * te, 2), 2) == round(ar / te, 2)   # the ratio redoes from the digits shown
    p("  turnover at each year end after the first purchase", "  ".join(f"{y - 1} {x:.1%}" for y, x in turns.items() if y > 2021))
    p("  turnover in all, first purchase included / cost / total return after cost", f"{sum(turns.values()):.1%} / {COST * sum(turns.values()):.2%} / {net - 1:+.1%}")
    w_nvda = rule("NVDA")
    bench = pd.Series({t: float(t == "SPY") for t in T})
    p("  with NVDA as last year's best: active share against SPY", f"{0.5 * (w_nvda - bench).abs().sum():.0%}")
    p("  with NVDA as last year's best: share of the variance", pct(risk_share(w_nvda, cov), 0))
spy_path = px["SPY"].loc[paths["equal weight"].index] / year_end.loc[2020, "SPY"]
spy_r = spy_path.pct_change().dropna()
p("SPY: $1 became / total return / worst year / volatility", f"${spy_path.iloc[-1]:.2f} / {spy_path.iloc[-1] - 1:+.1%} / {yearly.loc[2021:, 'SPY'].min():+.1%} / {spy_r.std() * np.sqrt(252):.1%}")
p("days of returns, 2021 to 31 October 2025", f"{len(spy_r)}")
y = 2022
shown = (100 * yearly.loc[y]).round(1)                           # the digits the post's table shows
others = [t for t in T if t != best[y - 1]]
by_hand = 0.40 * shown[best[y - 1]] + 0.15 * shown[others].sum()
p(f"by hand, {y}, 40% limit: 0.40 x {best[y - 1]} + 0.15 x sum of the other four", f"0.40 x {shown[best[y - 1]]:+.1f} + 0.15 x {shown[others].sum():+.1f} = {0.40 * shown[best[y - 1]]:+.2f} {0.15 * shown[others].sum():+.2f} = {by_hand:+.1f}")
assert round(by_hand, 1) == round(100 * res["last year's best, 40% limit"]["rets"][y], 1)
factors = [round(1 + x, 4) for x in res["last year's best"]["rets"].values()]
p("by hand, last year's best: product of (1 + return)", " x ".join(f"{x:.4f}" for x in factors) + f" = {np.prod(factors):.2f}")
assert round(np.prod(factors), 2) == round(1 + res["last year's best"]["total"], 2)
one = paths["last year's best"]
others_above = (one.loc["2023":] >= np.minimum(paths["equal weight"], paths["last year's best, 40% limit"]).loc["2023":]).sum()
p("last year's best: highest value before the end of 2022 / value at the end of 2022", f"${one.loc[:'2022'].max():.2f} on {one.loc[:'2022'].idxmax():%d %B %Y} / ${one.loc['2022'].iloc[-1]:.2f}")
p("last year's best: value at the end of 2021 / at the end of 2023", f"${one.loc['2021'].iloc[-1]:.2f} / ${one.loc['2023'].iloc[-1]:.2f}")
p("days from 2023 on which it was not below both other portfolios", f"{others_above}")
p("return of each ticker, end of 2020 to 31 October 2025", "  ".join(f"{t} {x:+.1%}" for t, x in (px.iloc[-1] / year_end.loc[2020] - 1).items()))
p("volatilities a year, 2021-2025", pct(np.sqrt(pd.Series(np.diag(cov), index=T)), 1))
p("average correlation: NVDA, GS, XOM with SPY / GLD with the other four", f"{px.pct_change().loc['2021':].corr().loc['SPY', ['NVDA', 'GS', 'XOM']].mean():.2f} / {px.pct_change().loc['2021':].corr().loc['GLD', T[:4]].mean():.2f}")

print("\n== equal weight bought at the end of 2020 and never traded again ==")
rel = px.loc[px.index.year >= 2021] / year_end.loc[2020]
held = (rel / len(T)).div((rel / len(T)).sum(axis=1), axis=0)
p("weights on the last day", pct(held.iloc[-1], 1))
p("first day NVDA's weight closed above 40%", f"{(held['NVDA'] > LIMIT5).idxmax():%d %B %Y}")
p("$1 became / total return", f"${(rel / len(T)).sum(axis=1).iloc[-1]:.2f} / {(rel / len(T)).sum(axis=1).iloc[-1] - 1:+.1%}")

# ---------------------------------------------------------------- charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Volatility of an equal-weight portfolio of made-up stocks, each at 30%")
ns = np.arange(1, 41)
for rho, col in [(1.0, cs.BLUE), (0.5, cs.MAROON), (0.0, cs.GREY)]:
    ax.plot(ns, 100 * mix_vol(ns, rho), color=col, label=f"every pair of stocks has a correlation of {rho:g}")
ax.axhline(100 * SIG * np.sqrt(0.5), color=cs.MAROON, lw=1, ls="--", label="floor at a correlation of 0.5")
cs.note(ax, f"4 stocks, correlation 0.5: {mix_vol(4, 0.5):.2%}", (4, 100 * mix_vol(4, 0.5)), (24, 22))
cs.note(ax, f"40 stocks, correlation 0.5: {mix_vol(40, 0.5):.2%}", (40, 100 * mix_vol(40, 0.5)), (-16, 24))
cs.note(ax, f"4 stocks, correlation 0: {mix_vol(4, 0.0):.2%}", (4, 100 * mix_vol(4, 0.0)), (14, -70))
cs.note(ax, f"floor at a correlation of 0.5: {SIG * np.sqrt(0.5):.2%}", (26, 100 * SIG * np.sqrt(0.5)), (0, -40), dot=False)
ax.set_ylim(0, 32)
ax.set_xlabel("Number of stocks in the portfolio")
ax.set_ylabel("Volatility of the portfolio (% a year)")
ax.legend()
cs.save(fig, OUT / "diversification.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "One dollar in three portfolios of the five tickers and in SPY, 2021 to October 2025")
for name, s, col in [("Last year's best", paths["last year's best"], cs.MAROON),
                     ("Last year's best, 40% limit", paths["last year's best, 40% limit"], cs.BLUE),
                     ("SPY", spy_path, cs.GREY),
                     ("Equal weight", paths["equal weight"], cs.PURPLE)]:
    ax.plot(s.index, s, color=col, label=name)
for name, off in [("last year's best", (8, -14)), ("last year's best, 40% limit", (8, 10)), ("equal weight", (8, -2))]:
    s = paths[name]
    cs.note(ax, f"${s.iloc[-1]:.2f}", (s.index[-1], s.iloc[-1]), off)
cs.note(ax, f"${spy_path.iloc[-1]:.2f}", (spy_path.index[-1], spy_path.iloc[-1]), (8, 0))
s = paths["last year's best"].loc["2022"]
cs.note(ax, f"end of 2022: ${s.iloc[-1]:.2f}", (s.index[-1], s.iloc[-1]), (30, -18))
s = paths["last year's best"].loc[:"2022"]
cs.note(ax, f"{s.idxmax():%d %B %Y}: ${s.max():.2f}", (s.idxmax(), s.max()), (14, 26))
ax.margins(x=0.09)
ax.set_ylim(0.4, 6.0)
ax.set_xlabel("Date")
ax.set_ylabel("Value of one dollar invested at the end of 2020 ($)")
ax.legend()
cs.save(fig, OUT / "portfolios.svg")
