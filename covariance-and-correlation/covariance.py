# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Covariance and correlation: why a mix is safer than its parts".

Two companies: Google (Alphabet, GOOGL) and Costco (COST), and a mix with half of the money in each.
Prices: one year of closes, adjusted for dividends, to 25 September 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/covariance-and-correlation/covariance.py
"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("covariance-and-correlation")
W = 0.5                                          # the mix: half of the money in each company


def p(label, value):
    print(f"{label:<78} {value}")


def half_up(x):
    """Round to two decimals the way it is done on paper: a 5 in the third decimal goes up."""
    return float(Decimal(f"{x:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def mix_sd(w, s1, s2, rho):
    """The three terms of the two-asset variance, and the standard deviation they give."""
    terms = [w ** 2 * s1 ** 2, (1 - w) ** 2 * s2 ** 2, 2 * w * (1 - w) * rho * s1 * s2]
    return terms, sum(terms) ** 0.5


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
year = ((px / px.shift(1) - 1).dropna() * 100).rename(columns={"GOOGL": "google", "COST": "costco"})
ten = year.tail(10)                              # the post's table: the last ten days
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")            # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------ the ten days ----
print("== ten days: closes in dollars, returns in percent ==")
start = px.index[-11]
p(f"{day(start)}: Google close / Costco close (the day before the ten)", f"{px.GOOGL[start]:.2f} / {px.COST[start]:.2f}")
for d in ten.index:
    p(f"{day(d)}: Google close, return / Costco close, return",
      f"{px.GOOGL[d]:.2f} {ten.google[d]:+.2f} / {px.COST[d]:.2f} {ten.costco[d]:+.2f}")

print("\n== covariance, from the digits Table 1 shows ==")
r = ten.round(2)                                 # the returns as Table 1 shows them
mean10 = (r.sum() / 10).round(2)
dev = (r - mean10).round(2)                      # Table 2: each day's deviation from its company's mean
prod = (dev.google * dev.costco).map(half_up)    # two decimals; 0.125 becomes 0.13, as on paper
p("sum of the ten returns, Google / Costco", f"{r.google.sum():+.2f} / {r.costco.sum():+.2f}")
p("mean, two decimals, Google / Costco", f"{mean10.google:+.2f} / {mean10.costco:+.2f}")
for d in ten.index:
    p(f"{day(d)}: Google deviation / Costco deviation / product", f"{dev.google[d]:+.2f} / {dev.costco[d]:+.2f} / {prod[d]:+.2f}")
p("days with a positive product / a negative product", f"{(prod > 0).sum()} / {(prod < 0).sum()}")
p("sum of the positive products / of the negative products", f"{prod[prod > 0].sum():+.2f} / {prod[prod < 0].sum():+.2f}")
p("sum of the ten products", f"{prod.sum():+.2f}")
cov10 = ten.google.cov(ten.costco)               # from the unrounded returns, to check the table against
p("covariance = sum / 9 (percent squared)", f"{prod.sum() / 9:.2f}")
p("the same covariance with returns as decimals", f"{(ten.google / 100).cov(ten.costco / 100):.7f}")
p("largest product / most negative product", f"{day(prod.idxmax())} {prod.max():+.2f} / {day(prod.idxmin())} {prod.min():+.2f}")
# The sum the post shows, redone from the digits shown, agrees with the unrounded returns.
assert round(prod.sum(), 2) == 6.01 and round(prod.sum() / 9, 2) == round(cov10, 2) == 0.67
assert abs((ten.google / 100).cov(ten.costco / 100) * 10_000 - cov10) < 1e-12
assert ((prod > 0) == ((ten.google - ten.google.mean()) * (ten.costco - ten.costco.mean()) > 0)).all()

print("\n== correlation ==")
sg, sc = round(r.google.std(), 3), round(r.costco.std(), 3)
s10, rho10 = ten.std(), ten.google.corr(ten.costco)
p("standard deviation of the ten returns, Google / Costco, three decimals", f"{sg:.3f} / {sc:.3f}")
p("the same, two decimals (the unrounded returns give the same)", f"{r.google.std():.2f} / {r.costco.std():.2f}")
both = round(sg * sc, 3)
p("product of the two standard deviations", f"{both:.3f}")
p("correlation = 0.67 / (product)", f"{0.67 / both:.2f}")
rho = round(0.67 / both, 2)
assert rho == round(rho10, 2) == 0.26
assert round((ten.google / 100).corr(ten.costco / 100), 2) == rho   # the unit divides out
assert (r.std().round(2) == s10.round(2)).all()
p("slope of Costco's return on Google's = correlation x ratio of the standard deviations", f"{rho:.2f} x {sc:.3f} / {sg:.3f} = {rho * sc / sg:.2f}")
assert round(rho * sc / sg, 2) == round(cov10 / ten.google.var(), 2)
assert abs(cov10 / ten.google.var() - rho10 * s10.costco / s10.google) < 1e-12   # the beta post's formula

print("\n== the mix: half Google, half Costco, at half and half at the start of each day ==")
mix10 = W * ten.google + (1 - W) * ten.costco
d = prod.idxmax()
p(f"{day(d)}: 0.5 x Google's return + 0.5 x Costco's return = the mix", f"0.5 x {r.google[d]:.2f} + 0.5 x {r.costco[d]:.2f} = {W * r.google[d] + (1 - W) * r.costco[d]:.2f}")
assert round(W * r.google[d] + (1 - W) * r.costco[d], 2) == round(mix10[d], 2)
p("standard deviation of the mix's ten daily returns, computed directly", f"{mix10.std():.2f}")
p("squares of the two standard deviations", f"{sg ** 2:.3f} / {sc ** 2:.3f}")
terms, sd = mix_sd(W, sg, sc, rho)
shown = sum(round(t, 3) for t in terms)
p("the three terms of the variance", " + ".join(f"{t:.3f}" for t in terms))
p("their sum / its square root", f"{shown:.3f} / {shown ** 0.5:.2f}")
average = round(W * sg + (1 - W) * sc, 3)
p("weighted average of the two standard deviations / its square", f"{average:.3f} ({average:.2f}) / {average ** 2:.3f}")
p("the mix below the weighted average by / below Costco alone by", f"{round(W * s10.google + (1 - W) * s10.costco, 2) - round(shown ** 0.5, 2):.2f} / {round(s10.costco, 2) - round(shown ** 0.5, 2):.2f}")
assert round(shown ** 0.5, 2) == round(sd, 2) == round(mix10.std(), 2) == round((W * r.google + (1 - W) * r.costco).std(), 2)
# the formula is exact for the sample numbers: no rounding, no assumption
assert abs(mix_sd(W, s10.google, s10.costco, rho10)[1] - mix10.std()) < 1e-12
low = round(year.google.rolling(10).corr(year.costco).min(), 2)
for what_if in [1, 0.5, rho, 0, -1, low]:
    t = [round(x, 3) for x in mix_sd(W, sg, sc, what_if)[0]]
    p(f"correlation {what_if:+.2f}: third term / variance / standard deviation", f"{t[2]:+.3f} / {sum(t):.3f} / {sum(t) ** 0.5:.2f}")
    assert round(sum(t) ** 0.5, 2) == round(mix_sd(W, sg, sc, what_if)[1], 2)
# at +1 the three terms are the square of the weighted average
assert abs(mix_sd(W, sg, sc, 1)[1] - (W * sg + (1 - W) * sc)) < 1e-12
assert round(average ** 2, 3) == round(sum(round(x, 3) for x in mix_sd(W, sg, sc, 1)[0]), 3)
# the correlation at which the mix's variance equals Costco's: below it the mix is below Costco alone
edge = (sc ** 2 - W ** 2 * sg ** 2 - (1 - W) ** 2 * sc ** 2) / (2 * W * (1 - W) * sg * sc)
p("the mix is below Costco alone when the correlation is below", f"{edge:.2f}")
assert abs(mix_sd(W, sg, sc, edge)[1] - sc) < 1e-12 and round(edge, 2) == 0.31
assert mix_sd(W, sg, sc, 0.5)[1] > sc > mix_sd(W, sg, sc, rho)[1]

print("\n== check yourself: every return of Costco doubled ==")
p("covariance / Costco's standard deviation / correlation", f"{2 * 0.67:.2f} / {2 * sc:.3f} / {2 * 0.67 / round(sg * 2 * sc, 3):.2f}")
assert round(ten.google.cov(2 * ten.costco), 2) == 1.34
assert round(ten.google.corr(2 * ten.costco), 2) == rho

# ---------------------------------------------------------------- the year ----
print("\n== the year ==")
sy, rho_y = year.std(), year.google.corr(year.costco)
mix_y = W * year.google + (1 - W) * year.costco
p("first / last day of returns / number of days", f"{year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y} / {len(year)}")
p("standard deviation, Google / Costco", f"{sy.google:.2f} / {sy.costco:.2f}")
p("covariance / correlation", f"{year.google.cov(year.costco):.2f} / {rho_y:.2f}")
p("weighted average of the two standard deviations", f"{W * sy.google + (1 - W) * sy.costco:.2f}")
p("standard deviation of the mix, directly / by the formula", f"{mix_y.std():.2f} / {mix_sd(W, sy.google, sy.costco, rho_y)[1]:.2f}")
assert abs(mix_y.std() - mix_sd(W, sy.google, sy.costco, rho_y)[1]) < 1e-12
assert round(W * round(sy.google, 2) + (1 - W) * round(sy.costco, 2), 2) == round(W * sy.google + (1 - W) * sy.costco, 2)

# Correlation on every run of ten days in the year, from unrounded returns.
slide = year.google.rolling(10).corr(year.costco).dropna()
p("ten-day correlation through the year: number of runs", len(slide))
p("ten-day correlation: lowest (run ends)", f"{slide.min():.2f} ({day(slide.idxmin())} {slide.idxmin().year})")
p("ten-day correlation: highest (run ends)", f"{slide.max():.2f} ({day(slide.idxmax())} {slide.idxmax().year})")
p("runs with a correlation below zero / above zero", f"{(slide < 0).sum()} / {(slide > 0).sum()}")
assert abs(slide.iloc[-1] - rho10) < 1e-9        # the chart's last point is the table's correlation

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.axvline(ten.google.mean(), color=cs.GREY, lw=1.2, ls="--", label="_")
ax.axhline(ten.costco.mean(), color=cs.GREY, lw=1.2, ls="--", label="the mean of each company")
up = prod > 0
ax.scatter(ten.google[up], ten.costco[up], color=cs.MAROON, s=48, zorder=3, label=f"product positive, {up.sum()} days")
ax.scatter(ten.google[~up], ten.costco[~up], color=cs.BLUE, s=48, marker="s", zorder=3, label=f"product negative, {(~up).sum()} days")
big, low = prod.idxmax(), prod.idxmin()
cs.note(ax, minus(f"{day(big)}: product {prod[big]:+.2f}"), (ten.google[big], ten.costco[big]), (-16, 14))
cs.note(ax, minus(f"{day(low)}: product {prod[low]:+.2f}"), (ten.google[low], ten.costco[low]), (14, 16))
ax.set_xlim(-4.6, 4.0)
ax.set_ylim(-2.6, 3.6)
ax.set_xlabel("Google's return that day (%)")
ax.set_ylabel("Costco's return that day (%)")
cs.title(ax, f"Ten days to {ten.index[-1]:%-d %B %Y}: Costco's return against Google's")
ax.legend()
cs.save(fig, OUT / "ten-days.svg")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(slide.index, slide, color=cs.MAROON, lw=2, label="correlation measured on the ten days ending that day")
ax.axhline(rho_y, color=cs.BLUE, lw=1.5, ls="--", label=f"correlation measured on the whole year, {rho_y:.2f}")
cs.note(ax, f"highest, {slide.max():.2f}", (slide.idxmax(), slide.max()), (-14, 2))
cs.note(ax, minus(f"lowest, {slide.min():.2f}"), (slide.idxmin(), slide.min()), (14, -2))
cs.note(ax, f"Table 1's ten days, {slide.iloc[-1]:.2f}", (slide.index[-1], slide.iloc[-1]), (-6, -138))
ax.set_ylim(-1.05, 1.05)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Last day of the run of ten days")
ax.set_ylabel("Correlation of Google's and Costco's daily returns")
cs.title(ax, "The correlation of Google and Costco on ten days at a time, through the year")
ax.legend()
cs.save(fig, OUT / "ten-day-correlation.svg")
