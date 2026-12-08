# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "matplotlib"]
# ///
"""Numbers and chart for the post "Linear regression".

One company: Morgan Stanley (MS). Each row is one trading day with two features and a label,
all returns in percent to two decimals, as the post's table shows them:
  feature 1: that day's return          feature 2: the return of the day before
  label:     the next day's return
A linear model predicts intercept + weight 1 x feature 1 + weight 2 x feature 2, and
scikit-learn's LinearRegression chooses the three numbers with the smallest sum of squared
misses on the training rows. The last ten rows are the test rows; the model is trained once
on the ten rows before them (the post's table) and once on all 237 rows before them.
Prices: one year of adjusted closes to 11 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/linear-regression/linear_regression.py
The post's numbers come from numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2 and scikit-learn 1.9.1.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("linear-regression")
F = ["ret", "before"]            # the two features
N = 10                           # rows in the small training set, and in the test set


def p(label, value):
    print(f"{label:<78} {value}")


day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent and returns to two decimals, as the post's table shows them.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["MS"]
ret = ((px / px.shift(1) - 1) * 100).round(2)
rows = pd.DataFrame({"close": px, "ret": ret, "before": ret.shift(1), "label": ret.shift(-1)}).dropna()

# Split by date, never shuffled: the last ten rows test, earlier rows train.
test = rows.iloc[-N:]
ten = rows.iloc[-2 * N:-N]       # the post's table: the ten rows before the test rows
year = rows.iloc[:-N]            # every row before the test rows, the ten included
new = test.index[0]              # the first day the ten-row model has not seen

# ------------------------------------------------------------- Table 1 ----
print("== Table 1: close in dollars, the two features and the label in percent ==")
first = px.index.get_loc(ten.index[0])
for d in px.index[first - 2:first]:
    p(f"{day(d)}: close / return (before the ten rows)", f"{px[d]:.2f} / {ret[d]:+.2f}")
for d, r in ten.iterrows():
    p(f"{day(d)}: close / return / return of the day before / label", f"{r.close:.2f} / {r.ret:+.2f} / {r.before:+.2f} / {r.label:+.2f}")
p(f"{day(new)}: close / return / return of the day before (label not known)", f"{px[new]:.2f} / {rows.ret[new]:+.2f} / {rows.before[new]:+.2f}")
read = pd.Timestamp("2026-08-20")   # the training row the post reads
i = px.index.get_loc(read)
p(f"{day(read)}: close the day before / close / next close", f"{px.iloc[i - 1]:.2f} / {px.iloc[i]:.2f} / {px.iloc[i + 1]:.2f}")

# ------------------------------------------- the model on the ten rows ----
model = LinearRegression().fit(ten[F], ten.label)
b, w1, w2 = round(model.intercept_, 3), round(model.coef_[0], 3), round(model.coef_[1], 3)
print("\n== the linear model trained on the ten rows ==")
p("intercept / weight of the day's return / weight of the return before", f"{b:+.3f} / {w1:+.3f} / {w2:+.3f}")


def by_hand(d):
    """The weighted sum as the post writes it: three-decimal weights, each product to three decimals."""
    parts = [b, round(w1 * rows.ret[d], 3), round(w2 * rows.before[d], 3)]
    return parts, round(sum(parts), 3)


pred = pd.Series(model.predict(rows[F]), index=rows.index).round(2)
for d in [new, read]:
    parts, total = by_hand(d)
    p(f"{day(d)}: intercept + weight 1 x return + weight 2 x return before", f"{parts[0]:+.3f} {parts[1]:+.3f} {parts[2]:+.3f} = {total:+.3f}")
    assert f"{total:.2f}" == f"{pred[d]:.2f}"          # the sum by hand is the library's prediction
p(f"{day(new)}: prediction", f"{pred[new]:+.2f}")
p(f"{day(new)}: next close / label / miss", f"{px.iloc[px.index.get_loc(new) + 1]:.2f} / {rows.label[new]:+.2f} / {rows.label[new] - pred[new]:+.2f}")

# one more unit of a feature moves the prediction by its weight
up = model.predict(pd.DataFrame({"ret": [rows.ret[new] + 1], "before": [rows.before[new]]}))[0]
p(f"{day(new)} with the day's return one point higher ({rows.ret[new] + 1:+.2f}): prediction", f"{up:+.3f}")
p("  change in the prediction", f"{up - model.predict(rows.loc[[new], F])[0]:+.3f}")
p("the return of the day before two points higher: change in the prediction", f"2 x {w2:+.3f} = {2 * w2:+.3f}")
zero = model.predict(pd.DataFrame({"ret": [0.0], "before": [0.0]}))[0]
p("both features zero: prediction (the intercept)", f"{zero:+.3f}")

# ------------------------------------------------------------- Table 2 ----
print("\n== Table 2: the ten training rows (percent) ==")
miss = (ten.label - pred[ten.index]).round(2)
sq = (miss ** 2).round(2)
for d in ten.index:
    p(f"{day(d)}: label / prediction / miss / squared", f"{ten.label[d]:+.2f} / {pred[d]:+.2f} / {miss[d]:+.2f} / {sq[d]:.2f}")
ss = round(sq.sum(), 2)
exact = ((ten.label - model.predict(ten[F])) ** 2).sum()
p("sum of the squared misses, from the two-decimal numbers shown", f"{ss:.2f}")
p("the same sum without rounding the predictions first", f"{exact:.2f}")
p(f"{day(read)}: label - prediction = miss", f"{ten.label[read]:+.2f} - {pred[read]:+.2f} = {miss[read]:+.2f}")
assert abs(ten.label[read] - pred[read] - miss[read]) < 1e-9

# ------------------------------------------------------------- Table 3 ----
# Any three numbers make a model. Each is one stated rule, evaluated on the ten rows.
print("\n== Table 3: sum of squared misses on the ten training rows, by the three numbers ==")
guess = DummyRegressor(strategy="mean").fit(ten[F], ten.label)
avg = round(ten.label.mean(), 2)
assert abs(guess.predict(ten[F])[0] - avg) < 1e-9
p("average label of the ten rows", f"{ten.label.mean():+.3f}")


def total(b0, a1, a2):
    return ((ten.label - (b0 + a1 * ten.ret + a2 * ten.before)) ** 2).sum()


candidates = {"least squares": (b, w1, w2), "average guess": (avg, 0, 0), "repeat the day's return": (0, 1, 0)}
for name, c in candidates.items():
    p(f"{name}: intercept, weight 1, weight 2 / sum of squared misses", f"{c[0]:+.3f} {c[1]:+.3f} {c[2]:+.3f} / {total(*c):.2f}")
ss_guess = total(avg, 0, 0)
assert abs(total(b, w1, w2) - exact) < 0.005 and all(total(*c) >= exact for c in candidates.values())
p("least squares / average guess: sum divided by 10 = mean squared error", f"{exact / N:.2f} / {ss_guess / N:.2f}")

# ---------------------------------------------- the year and the test ----
print("\n== the split ==")
p("rows in the year (days with both features and a label)", len(rows))
p("the ten training rows: first / last day", f"{ten.index[0]:%d %B %Y} / {ten.index[-1]:%d %B %Y}")
p("all rows before the test rows: number / first / last day", f"{len(year)} / {year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y}")
p("test rows: number / first / last day", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("last close in the file (the label of the last test row needs it)", f"{px.index[-1]:%d %B %Y}")

print("\n== mean squared error on training rows and on the ten test rows ==")
for name, train in [("ten rows", ten), (f"{len(year)} rows", year)]:
    m = LinearRegression().fit(train[F], train.label)
    g = DummyRegressor(strategy="mean").fit(train[F], train.label)
    p(f"{name}: intercept / weight 1 / weight 2 / average label", f"{m.intercept_:+.3f} / {m.coef_[0]:+.3f} / {m.coef_[1]:+.3f} / {train.label.mean():+.3f}")
    err = {k: (mean_squared_error(train.label, e.predict(train[F])), mean_squared_error(test.label, e.predict(test[F]))) for k, e in [("model", m), ("guess", g)]}
    for k, (tr, te) in err.items():
        p(f"{name}, the {k}: MSE on its training rows / on the test rows", f"{tr:.2f} / {te:.2f}")
    assert err["model"][0] <= err["guess"][0]          # true for every training set: the guess is one of the candidates

# ------------------------------------------------------------------ chart ----
# The sum of squared misses on the ten rows as one weight changes and the other two numbers stay
# as fitted. A plot of one function: the lowest point is marked from the library's fit.
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.8))
w = np.linspace(w1 - 1.25, w1 + 1.25, 201)
rest = ten.label.to_numpy() - model.intercept_ - model.coef_[1] * ten.before.to_numpy()
curve = ((rest[:, None] - w[None, :] * ten.ret.to_numpy()[:, None]) ** 2).sum(axis=0)
assert (curve >= exact - 1e-9).all()
at0 = ((rest - 0 * ten.ret.to_numpy()) ** 2).sum()
print("\n== Figure 1 ==")
p("sum of squared misses with weight 1 set to 0, the other two as fitted", f"{at0:.2f}")
ax.plot(w, curve, color=cs.MAROON, lw=2, label="sum of squared misses on the ten training rows")
cs.note(ax, minus(f"least squares: weight {model.coef_[0]:.3f}, sum {exact:.2f}"), (model.coef_[0], exact), (0, 44))
cs.note(ax, f"weight 0: sum {at0:.2f}", (0, at0), (34, -30))
ax.set_ylim(0, curve.max() * 1.05)
ax.set_xlabel("Weight of the day's return (the other two numbers as fitted)")
ax.set_ylabel("Sum of squared misses (percent squared)")
cs.title(ax, "Morgan Stanley, ten rows: the sum of squared misses for each weight")
ax.legend()
cs.save(fig, OUT / "sum-of-squares.svg")
