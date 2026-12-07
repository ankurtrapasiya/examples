# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "Value is an estimate".

Every number is made up and round, so each one can be redone by hand: present value, a stream of
dividends, the Gordon growth formula, the margin of safety, book value, and one small
discounted-cash-flow valuation with its two inputs moved one point each way.
A valuation needs dividends or cash flows, and the blog's data holds only prices, so no market
data is used.  Run:  uv run examples/value-is-an-estimate/valuation.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("value-is-an-estimate")


def p(label, value):
    print(f"{label:<72} {value}")


def pv(cash, rate, years):
    """Value today of one payment: divide by (1 + rate) once per year."""
    return cash / (1 + rate) ** years


def gordon(next_dividend, rate, growth):
    """Value today of a dividend that grows at a steady rate forever."""
    assert growth < rate, "the formula only works when growth is below the discount rate"
    return next_dividend / (rate - growth)


# ------------------------------------------------------- present value ----
print("== made-up: present value of one payment ==")
RATES = (0.03, 0.06, 0.09)
p("$1,000 today at 6%: after 1 year / after 2 years", f"{1000 * 1.06:,.2f} / {1000 * 1.06 ** 2:,.2f}")
p("1.06 squared", f"{1.06 ** 2:.4f}")
for n in (1, 2, 10, 30):
    p(f"$1,000 due in {n} year(s) at 3% / 6% / 9%", " / ".join(f"{pv(1000, r, n):,.2f}" for r in RATES))
p("1.06 to the power 10", f"{1.06 ** 10:.5f}")
p("$1,000 in 10 years: value at 9% as a share of the value at 3%", f"{pv(1000, 0.09, 10) / pv(1000, 0.03, 10):.0%}")

# ------------------------------------------------- a stream of payments ----
print("\n== made-up: KO pays a $3 dividend every year, discount rate 6% ==")
D, R = 3.0, 0.06
five = [pv(D, R, k) for k in range(1, 6)]
for k, v in enumerate(five, 1):
    p(f"year {k}: 3 / 1.06^{k} = 3 / {1.06 ** k:.4f}", f"{v:.2f}")
p("five years: sum / sum of the rounded rows", f"{sum(five):.2f} / {sum(round(v, 2) for v in five):.2f}")
p("the five dividends, not discounted: 5 x 3", f"{5 * D:.0f}")


def running(years):
    """Value today of the first `years` dividends."""
    return sum(pv(D, R, k) for k in range(1, years + 1))


for n in (10, 30, 50, 100):
    p(f"first {n} years", f"{running(n):.2f}")
p("forever, D / r = 3 / 0.06", f"{D / R:.2f}")
p("check: sum of the first 1,000 years", f"{running(1000):.2f}")
assert abs(running(1000) - D / R) < 1e-9
p("years 6 onward: 50.00 - five years", f"{D / R - sum(five):.2f}")
p("share of the forever value in the first 5 / first 30 years", f"{sum(five) / (D / R):.0%} / {running(30) / (D / R):.0%}")
p("the dividend of year 100, value today (dollars)", f"{pv(D, R, 100):.4f}")

# --------------------------------------------------------- Gordon growth ----
print("\n== made-up: KO's $3 dividend grows at a steady rate, discount rate 6% ==")
GROWTHS = (0.0, 0.02, 0.03, 0.04, 0.05, 0.055)
for g in GROWTHS:
    p(f"growth {g:.1%}, gap {100 * (R - g):.1f}%: 3 / ({R:.2f} - {g:.3f}) = 3 / {R - g:.3f}", f"{gordon(D, R, g):.2f}")
grown = sum(D * 1.02 ** (k - 1) / 1.06 ** k for k in range(1, 2001))
p("check, growth 2%: sum of 2,000 years of growing dividends", f"{grown:.2f}")
assert abs(grown - gordon(D, R, 0.02)) < 1e-9
p("growth 4% to 5%: change in value", f"{gordon(D, R, 0.05) / gordon(D, R, 0.04) - 1:+.0%}")
p("growth 2% to 3%: change in value", f"{gordon(D, R, 0.03) / gordon(D, R, 0.02) - 1:+.0%}")
p("highest / lowest value in the table", f"{gordon(D, R, 0.055) / gordon(D, R, 0.0):.0f} times")
p("growth 5% against growth 2%: value 300 / 75, gap 4% / 1%", f"{gordon(D, R, 0.05) / gordon(D, R, 0.02):.0f} times / {(R - 0.02) / (R - 0.05):.0f} times")
p("growth 7%, above the discount rate: 3 / (0.06 - 0.07), a negative value", f"{D / (R - 0.07):.0f}")

# ------------------------------------------------------ margin of safety ----
print("\n== made-up: margin of safety on KO, value $75 (growth rate 2%) ==")
VALUE = gordon(D, R, 0.02)
for price in (50, 60, 75, 100):
    implied = R - D / price                                  # Gordon solved for growth: g = r - D / P
    p(f"price {price}: margin (75 - {price}) / 75; growth at which {price} is the value", f"{(VALUE - price) / VALUE:+.0%}; {R:.2f} - 3/{price} = {implied:.1%}")
p("to keep a 20% margin on a value of 75, pay at most 75 x (1 - 0.20)", f"{VALUE * (1 - 0.20):.2f}")
p("price 60 against the value with no growth: 60 - 50", f"{60 - gordon(D, R, 0.0):.2f}")

# ------------------------------------------------------------ book value ----
print("\n== made-up: book value, in billions of dollars except per share ==")
for name, assets, liabilities, shares, price in [("F", 260, 220, 4.0, 8.0), ("JPM", 400, 340, 3.0, 28.0), ("KO", 100, 80, 4.0, 50.0)]:
    book = assets - liabilities
    per_share = book / shares
    p(f"{name}: assets {assets} - liabilities {liabilities} = book; / {shares} bn shares; price {price:.2f}", f"book {book}, {per_share:.2f} a share, price-to-book {price / per_share:.1f}")

# -------------------------------------------- worked example: a small DCF ----
print("\n== made-up worked example: COST, cash per share, five forecast years ==")
FLOWS = (4, 6, 8, 10, 12)
BASE_R, BASE_G = 0.09, 0.03


def dcf(rate=BASE_R, growth=BASE_G):
    """Value today of the forecast years, and of the terminal value that stands for every later year."""
    years = len(FLOWS)
    forecast = sum(pv(cf, rate, k) for k, cf in enumerate(FLOWS, 1))
    terminal = FLOWS[-1] * (1 + growth) / (rate - growth)    # value at the end of the last forecast year
    return forecast, pv(terminal, rate, years)


for k, cf in enumerate(FLOWS, 1):
    p(f"year {k}: {cf} / 1.09^{k} = {cf} / {1.09 ** k:.4f}", f"{pv(cf, BASE_R, k):.2f}")
forecast, terminal_today = dcf()
total = forecast + terminal_today
p("forecast years: sum / sum of the rounded rows", f"{forecast:.2f} / {sum(round(pv(cf, BASE_R, k), 2) for k, cf in enumerate(FLOWS, 1)):.2f}")
p("cash forecast for the five years, not discounted", f"{sum(FLOWS)}")
p("year 6 cash: 12 x 1.03", f"{FLOWS[-1] * (1 + BASE_G):.2f}")
p("terminal value at the end of year 5: 12.36 / (0.09 - 0.03)", f"{FLOWS[-1] * (1 + BASE_G) / (BASE_R - BASE_G):.2f}")
p("terminal value today: 206.00 / 1.09^5 = 206.00 / 1.5386", f"{terminal_today:.2f}")
p("total value: forecast years + terminal value", f"{forecast:.2f} + {terminal_today:.2f} = {total:.2f}")
p("terminal value as a share of the total", f"{terminal_today / total:.0%}")

print("\n== the two inputs moved one point each way ==")
GRID_R, GRID_G = (0.08, 0.09, 0.10), (0.02, 0.03, 0.04)
grid = {(r, g): sum(dcf(r, g)) for r in GRID_R for g in GRID_G}
for r in GRID_R:
    p(f"discount rate {r:.0%}, growth rate 2% / 3% / 4%", " / ".join(f"{grid[r, g]:.2f}" for g in GRID_G))
low, high = grid[0.10, 0.02], grid[0.08, 0.04]
p("lowest / base / highest", f"{low:.2f} / {total:.2f} / {high:.2f}")
p("highest divided by lowest", f"{high / low:.2f}")
p("lowest and highest against the base", f"{low / total - 1:+.0%} / {high / total - 1:+.0%}")
p("forecast years across the grid: lowest / highest", f"{min(dcf(r, 0.03)[0] for r in GRID_R):.2f} / {max(dcf(r, 0.03)[0] for r in GRID_R):.2f}")
p("growth 3% to 4% at a 9% rate: 192.00 - 163.67", f"{round(grid[0.09, 0.04], 2) - round(total, 2):.2f}")

print("\n== margin of safety at two prices ==")
for price in (120, 150):
    p(f"price {price}: margin against the base {total:.2f} / against the lowest {low:.2f}", f"{(total - price) / total:+.0%} / {(low - price) / low:+.0%}")

# ---------------------------------------------------------------- charts ----
cs.apply()

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "The value today of 1,000 dollars paid in each future year, at three discount rates")
years = np.arange(0, 31)
for r, col in zip(RATES, [cs.BLUE, cs.MAROON, cs.AMBER]):
    ax.plot(years, pv(1000, r, years), color=col, marker="o", ms=2.5, label=f"discount rate {r:.0%}")
    cs.note(ax, f"${pv(1000, r, 10):,.2f}", (10, pv(1000, r, 10)), (8, 10) if r < 0.09 else (-8, -12))
    cs.note(ax, f"${pv(1000, r, 30):,.2f}", (30, pv(1000, r, 30)), (8, 0))
ax.set_ylim(0, 1050)
ax.set_xlim(-1, 34.5)                                        # room for the labels at 30 years
ax.set_xlabel("Years until the $1,000 is paid")
ax.set_ylabel("Value today (dollars)")
ax.legend()
cs.save(fig, OUT / "discounting.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "A 3 dollar dividend every year at 6%: the value today of the first years, added up")
n = np.arange(1, 101)
totals = np.cumsum(pv(D, R, n))
ax.plot(n, totals, color=cs.MAROON, label="value today of the dividends up to that year")
ax.axhline(D / R, color=cs.BLUE, lw=1, ls="--", label=f"value of the dividend paid forever, ${D / R:.2f}")
for k, dxy in [(5, (18, -4)), (30, (14, -22)), (100, (-10, -22))]:
    cs.note(ax, f"{k} years: ${totals[k - 1]:.2f}", (k, totals[k - 1]), dxy)
ax.set_ylim(0, 56)
ax.set_xlabel("Number of years of dividends counted")
ax.set_ylabel("Value today (dollars)")
ax.legend()
cs.save(fig, OUT / "stream.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "Gordon growth: the value of a 3 dollar dividend against the growth rate")
gs = np.linspace(0, 0.055, 200)
ax.plot(100 * gs, D / (R - gs), color=cs.MAROON, label="value = 3 / (6% − growth rate)")
for g, dxy in [(0.0, (16, 22)), (0.02, (-4, 26)), (0.04, (-14, 20)), (0.05, (-14, 14)), (0.055, (-14, 0))]:
    cs.note(ax, f"at {g:.1%}: ${gordon(D, R, g):.2f}", (100 * g, gordon(D, R, g)), dxy)
ax.set_ylim(0, 640)
ax.set_xlabel("Growth rate of the dividend (% a year), discount rate fixed at 6%")
ax.set_ylabel("Value today (dollars a share)")
ax.legend()
cs.save(fig, OUT / "gordon.svg")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.title(ax, "The value of the share against the discount rate and the growth rate")
rs = np.arange(0.08, 0.1001, 0.0025)
for g, col in zip(GRID_G, [cs.GREY, cs.MAROON, cs.BLUE]):
    ax.plot(100 * rs, [sum(dcf(r, g)) for r in rs], color=col, marker="o", ms=3, label=f"growth rate {g:.0%}")
cs.note(ax, f"base: ${total:.2f}", (9, total), (30, 70))
cs.note(ax, f"highest: ${high:.2f}", (8, high), (14, 12))
cs.note(ax, f"lowest: ${low:.2f}", (10, low), (-14, -16))
ax.set_ylim(80, 260)
ax.set_xlabel("Discount rate (% a year)")
ax.set_ylabel("Value today (dollars a share)")
ax.legend()
cs.save(fig, OUT / "dcf.svg")
