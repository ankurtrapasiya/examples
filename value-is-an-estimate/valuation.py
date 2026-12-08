# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and the chart for the post "Value is an estimate: discounting, growth and the margin of safety".

One company: Costco (COST).
Facts: quoted.csv holds one year of closing prices as quoted (not adjusted for dividends) to
18 September 2026, the last trading day before the post's date. dividends.csv holds every dividend
per share on Yahoo Finance's record before that date. Both were downloaded once from Yahoo Finance
and are kept next to this file, so the numbers never move.
Assumptions, never facts: the discount rate, next year's dividend and every future growth rate.
Run:  uv run examples/value-is-an-estimate/valuation.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("value-is-an-estimate")
HERE = Path(__file__).parent


def p(label, value):
    print(f"{label:<74} {value}")


def pv(cash, rate, years):
    """Value today of one payment: divide by (1 + rate) once per year."""
    return cash / (1 + rate) ** years


def gordon(next_dividend, rate, growth):
    """Value today of a dividend that grows at a steady rate forever."""
    assert growth < rate, "the formula only works when growth is below the discount rate"
    return next_dividend / (rate - growth)


day = lambda d: f"{d.day} {d:%B %Y}"

# ------------------------------------------------------------ the facts ----
print("== facts: the price ==")
quoted = pd.read_csv(HERE / "quoted.csv", index_col="date", parse_dates=True).COST.round(2)
PRICE = quoted.iloc[-1]
p("closing prices: first day / last day / number of days", f"{day(quoted.index[0])} / {day(quoted.index[-1])} / {len(quoted)}")
p(f"close on {day(quoted.index[-1])}", f"{PRICE:.2f}")
p("lowest close of the year (day)", f"{quoted.min():,.2f} ({day(quoted.idxmin())})")
p("highest close of the year (day)", f"{quoted.max():,.2f} ({day(quoted.idxmax())})")

print("\n== facts: the dividends on Yahoo Finance's record ==")
div = pd.read_csv(HERE / "dividends.csv", index_col="date", parse_dates=True).dividend
p("payments on the record: number / first date / last date", f"{len(div)} / {day(div.index[0])} / {day(div.index[-1])}")
# A large payment is one more than three times the payment before it on the record.
large = div[div > 3 * div.shift(1)]
small = div.drop(large.index)
p("large payments on the whole record", ", ".join(f"{v:.2f} ({day(d)})" for d, v in large.items()))
assert small.max() < large.min() / 3

YEARS = range(2016, 2026)
count = small.groupby(small.index.year).size().loc[list(YEARS)]
yearly = small.groupby(small.index.year).sum().loc[list(YEARS)].round(2)
growth = (yearly / yearly.shift(1) - 1) * 100
big = large.groupby(large.index.year).sum()
assert (count == 4).all()                       # four smaller payments in every calendar year
for y in YEARS:
    p(f"{y}: the four dividends / growth from the year before / large payment",
      f"{yearly[y]:.2f} / {'' if np.isnan(growth[y]) else f'{growth[y]:+.1f}%'} / {f'{big[y]:.2f}' if y in big.index else ''}")
p("growth from the year before: lowest / highest", f"{growth.min():.1f}% ({growth.idxmin()}) / {growth.max():.1f}% ({growth.idxmax()})")
big10 = big.reindex(list(YEARS)).dropna()
p("2016 to 2025: the forty dividends together / the large payments together", f"{yearly.sum():.2f} / {big10.sum():.2f} ({len(big10)} payments)")
this_year = div[div.index.year == 2026]
p("2026, to the end of the record", ", ".join(f"{v:.2f} ({day(d)})" for d, v in this_year.items()))
p("the four latest dividends / their sum", f"{', '.join(f'{v:.2f}' for v in small.tail(4))} / {small.tail(4).sum():.2f}")

# ------------------------------------------------------ the assumptions ----
print("\n== ASSUMPTIONS (not facts, not forecasts of Costco) ==")
R = 0.08                                        # assumed discount rate, a year
D1 = round(4 * small.iloc[-1], 2)               # assumed dividend of the next year: the latest payment, four times
p("assumed discount rate", f"{R:.0%}")
p(f"assumed dividend of the next year: 4 x {small.iloc[-1]:.2f}", f"{D1:.2f}")

# -------------------------------------------------------- present value ----
print("\n== present value of one payment (assumed discount rates) ==")
RATES = (0.06, 0.08, 0.10)
p("$100 today at 8%: after one year", f"{100 * (1 + R):.2f}")
for n in (1, 10, 30):
    p(f"${D1:.2f} paid in {n} year(s), value today at 6% / 8% / 10%", " / ".join(f"{pv(D1, r, n):.2f}" for r in RATES))
p("1.08 to the power 10", f"{(1 + R) ** 10:.4f}")
p(f"{D1:.2f} / {(1 + R) ** 10:.4f}", f"{D1 / round((1 + R) ** 10, 4):.2f}")
p("paid in 30 years: value at 10% as a share of the value at 6%", f"{pv(D1, 0.10, 30) / pv(D1, 0.06, 30):.0%}")

# -------------------------------------------------- a stream of payments ----
print(f"\n== a stream: ${D1:.2f} every year, assumed discount rate 8%, no growth ==")


def running(years):
    """Value today of the first `years` payments."""
    return sum(pv(D1, R, k) for k in range(1, years + 1))


forever = D1 / R
p(f"forever: {D1:.2f} / {R:.2f}", f"{forever:.2f}")
assert abs(running(2000) - forever) < 1e-9      # adding the years one by one reaches the formula
p("the payment of year 100, value today (dollars)", f"{pv(D1, R, 100):.4f}")

# --------------------------------------------------------- Gordon growth ----
print(f"\n== Gordon growth: ${D1:.2f} next year, assumed discount rate 8%, assumed growth rates ==")
GROWTHS = (0.0, 0.02, 0.04, 0.06, 0.07, 0.075)
for g in GROWTHS:
    p(f"growth {g:.1%}, gap {100 * (R - g):.1f}%: {D1:.2f} / {R - g:.3f}", f"{gordon(D1, R, g):,.2f}")
grown = sum(D1 * 1.02 ** (k - 1) / (1 + R) ** k for k in range(1, 3001))
p("check, growth 2%: 3,000 years of growing dividends added one by one", f"{grown:.2f}")
assert abs(grown - gordon(D1, R, 0.02)) < 1e-6
p("two points of growth, 0% to 2%: value rises by", f"{gordon(D1, R, 0.02) / gordon(D1, R, 0.0) - 1:.0%}")
p("one point of growth, 6% to 7%: value is multiplied by", f"{gordon(D1, R, 0.07) / gordon(D1, R, 0.06):.2f}")
p("half a point of growth, 7% to 7.5%: value is multiplied by", f"{gordon(D1, R, 0.075) / gordon(D1, R, 0.07):.2f}")
p("highest value of the table / lowest", f"{gordon(D1, R, GROWTHS[-1]) / gordon(D1, R, 0.0):.0f}")

print("\n== the gap at which the formula's value equals the quoted price ==")
gap = round(D1 / PRICE, 6)                      # the post shows the gap with these digits
g_price = R - gap
p(f"gap = {D1:.2f} / {PRICE:.2f}", f"{gap:.6f} = {gap:.4%} = {gap:.2%}")
p("growth rate at an assumed 8% discount rate: 8% - gap", f"{g_price:.4%} = {g_price:.2%}")
for r in RATES:
    p(f"growth rate at an assumed {r:.0%} discount rate", f"{r - gap:.2%}")
lower = D1 / (gap + 0.01)
p(f"gap one point wider, {gap + 0.01:.4%}: {D1:.2f} / {gap + 0.01:.6f}", f"{lower:.2f}")
assert abs(lower - D1 / (D1 / PRICE + 0.01)) < 0.02          # the rounded gap moves the value by less than 2 cents
p("growth one point lower / discount rate one point higher (same gap)", f"{g_price - 0.01:.2%} at 8% / {g_price:.2%} at 9%")
p("fall from the quoted price", f"{PRICE - lower:.2f} = {1 - lower / PRICE:.0%}")
p("gap one point narrower (growth 8.34% at 8%, or 7.34% at 7%)", f"{gap - 0.01:.4%}: negative, so the formula gives a negative number")
p("years of Table 1 with growth above the assumed 8%", f"{(growth > 100 * R).sum()} of {growth.notna().sum()}")
p("gap with 2025's growth as the growth rate: 8% - 12.4%", f"{100 * R - round(growth[2025], 1):.1f}%")

# ------------------------------------------------------ margin of safety ----
print("\n== margin of safety = (value - price) / value, two assumed growth rates ==")
V_LOW, V_HIGH = gordon(D1, R, 0.07), gordon(D1, R, 0.075)
PRICES = {f"lowest close, {day(quoted.idxmin())}": quoted.min(),
          f"close on {day(quoted.index[-1])}": PRICE,
          f"highest close, {day(quoted.idxmax())}": quoted.max()}
for name, price in PRICES.items():
    p(f"{name}: {price:,.2f}: margin on {V_LOW:,.2f} / on {V_HIGH:,.2f}",
      f"{(V_LOW - price) / V_LOW:+.0%} / {(V_HIGH - price) / V_HIGH:+.0%}")
p(f"({V_HIGH:,.2f} - {PRICE:.2f}) / {V_HIGH:,.2f}", f"{V_HIGH - PRICE:.2f} / {V_HIGH:,.2f} = {(V_HIGH - PRICE) / V_HIGH:.3f}")
p(f"the last close above the lower value: {PRICE:.2f} / {V_LOW:.2f} - 1", f"{PRICE / V_LOW - 1:.0%}")
p("growth rate that uses up the margin at the last close: 7.5% - 7.34%", f"{0.075 - round(g_price, 4):.2%}")

# ------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
cs.title(ax, f"Assumed 8% discount rate and ${D1:.2f} dividend: value against the growth rate")
gs = np.linspace(0, 0.0762, 300)
ax.plot(100 * gs, D1 / (R - gs), color=cs.MAROON, label=f"value = assumed dividend {D1:.2f} / (assumed 8% − growth rate)")
ax.axhline(PRICE, color=cs.BLUE, lw=1, ls="--", label=f"closing price on {day(quoted.index[-1])}, ${PRICE:.2f}")
cs.note(ax, f"growth 0%: ${gordon(D1, R, 0):.2f}", (0, gordon(D1, R, 0)), (14, 24))
cs.note(ax, f"growth 6%: ${gordon(D1, R, 0.06):.2f}", (6, gordon(D1, R, 0.06)), (-30, 26))
cs.note(ax, f"growth {g_price - 0.01:.2%}, gap {gap + 0.01:.4%}: ${lower:.2f}", (100 * (g_price - 0.01), lower), (-34, 52))
cs.note(ax, f"growth {g_price:.2%}, gap {gap:.4%}: the price, ${PRICE:.2f}", (100 * g_price, PRICE), (-30, 20))
cs.note(ax, f"growth 7.5%: ${V_HIGH:,.2f}", (7.5, V_HIGH), (-22, 8))
ax.set_ylim(0, 1650)
ax.set_xlim(-0.2, 8)
ax.set_xlabel("Assumed growth rate of the dividend (% a year)")
ax.set_ylabel("The formula's value (dollars a share)")
ax.legend()
cs.save(fig, OUT / "gordon.svg")
