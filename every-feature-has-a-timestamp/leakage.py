# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "matplotlib"]
# ///
"""Numbers and chart for the post "Every feature has a timestamp".

One company: Costco (COST). Each row is one trading day, and the prediction for a row is made at
the close of its day.
  feature:        the two-day return to that day's close          (known at that close)
  label:          the next day's return                           (known one close later)
  leaked feature: the two-day return to the NEXT day's close      (known one close later)
The leaked feature is the feature column moved up one row. The same straight line is trained on
each column and scored on the same ten test rows, beside a plain rule.
Prices: one year of adjusted closes to 15 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/every-feature-has-a-timestamp/leakage.py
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("every-feature-has-a-timestamp")
TEST_DAYS = 10


def p(label, value):
    print(f"{label:<78} {value}")


day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["COST"]
one_day = ((px / px.shift(1) - 1) * 100).round(2)       # change from the close before, in percent
two_day = ((px / px.shift(2) - 1) * 100).round(2)       # change from the close two trading days before
table = pd.DataFrame({
    "close": px,
    "feature": two_day,             # uses closes up to the row's own day
    "leaked": two_day.shift(-1),    # the same column one row up: it uses the next day's close
    "label": one_day.shift(-1),     # the next day's return
})
rows = table.dropna()               # the first two days have no feature, the last has no label

# Earlier days train, the last ten days test: split by date, never shuffled.
train, test = rows.iloc[:-TEST_DAYS], rows.iloc[-TEST_DAYS:]
loc = px.index.get_loc

# ------------------------------------------------- the rows of the table ----
print("== Table 1: close in dollars; feature, leaked feature and label in percent ==")
first = loc(test.index[0])
for d in px.index[first - 2:first]:
    p(f"{day(d)}: close (before the ten rows)", f"{px[d]:.2f}")
for d, r in test.iterrows():
    p(f"{day(d)}: close / feature / leaked feature / label", f"{r.close:.2f} / {r.feature:+.2f} / {r.leaked:+.2f} / {r.label:+.2f}")
last = px.index[-1]
assert np.isnan(table.leaked[last]) and np.isnan(table.label[last])
p(f"{day(last)}: close / feature (no leaked feature and no label: no later close)", f"{px[last]:.2f} / {table.feature[last]:+.2f}")

d = pd.Timestamp("2026-09-11")                          # the row the post reads
b2, b1, nxt = px.index[loc(d) - 2], px.index[loc(d) - 1], px.index[loc(d) + 1]
print(f"\n== the row of {day(d)} ==")
p(f"closes: {day(b2)} / {day(b1)} / {day(d)} / {day(nxt)}", f"{px[b2]:.2f} / {px[b1]:.2f} / {px[d]:.2f} / {px[nxt]:.2f}")
p(f"feature = close {day(d)} / close {day(b2)} - 1", f"{px[d]:.2f} / {px[b2]:.2f} - 1 = {(px[d] / px[b2] - 1) * 100:+.2f}%")
p(f"label = close {day(nxt)} / close {day(d)} - 1", f"{px[nxt]:.2f} / {px[d]:.2f} - 1 = {(px[nxt] / px[d] - 1) * 100:+.2f}%")
p(f"leaked feature = close {day(nxt)} / close {day(b1)} - 1", f"{px[nxt]:.2f} / {px[b1]:.2f} - 1 = {(px[nxt] / px[b1] - 1) * 100:+.2f}%")
p(f"feature in the row of {day(nxt)} (the same number as the leaked cell above)", f"{table.feature[nxt]:+.2f}")
# The leaked two-day return is near enough the day's own return plus the label (returns compound, they do not add).
p(f"return of {day(d)} + label = sum, beside the leaked feature", f"{one_day[d]:+.2f} + {test.label[d]:+.2f} = {one_day[d] + test.label[d]:+.2f}, leaked {test.leaked[d]:+.2f}")
same = int((rows.leaked.to_numpy()[:-1] == rows.feature.to_numpy()[1:]).sum())
assert same == len(rows) - 1                            # every leaked cell is the feature cell of the next row
p("rows whose leaked cell is the feature cell of the row below", f"{same} of {len(rows) - 1} pairs of rows")

print("\n== the year and the split ==")
p("closes in the year: number / first day / last day", f"{len(px)} / {px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
p("rows with a feature, a leaked feature and a label", len(rows))
p("training rows: number / first day / last day", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows: number / first day / last day", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("last training row: its label uses the close of", day(px.index[loc(train.index[-1]) + 1]))

# ------------------------------------------------------------ the models ----
# One method, a least-squares line; only the column it is given changes. The plain rule ignores
# the column and always predicts the average label of the training rows.
plain = DummyRegressor(strategy="mean").fit(train[["feature"]], train.label)
line = LinearRegression().fit(train[["feature"]], train.label)
leaky = LinearRegression().fit(train[["leaked"]], train.label)

# The post writes each line with three decimals and the plain rule with two, and predicts from those.
avg = round(float(plain.predict(test[["feature"]])[0]), 2)
a, b = round(line.intercept_, 3), round(line.coef_[0], 3)
a_leak, b_leak = round(leaky.intercept_, 3), round(leaky.coef_[0], 3)
mse = lambda pred: ((test.label - pred) ** 2).mean()
shown = {
    "plain rule": mse(avg),
    "line on the feature": mse(a + b * test.feature),
    "line on the leaked feature": mse(a_leak + b_leak * test.leaked),
    "line on the leaked feature, given the feature instead": mse(a_leak + b_leak * test.feature),
}
exact = {
    "plain rule": mean_squared_error(test.label, plain.predict(test[["feature"]])),
    "line on the feature": mean_squared_error(test.label, line.predict(test[["feature"]])),
    "line on the leaked feature": mean_squared_error(test.label, leaky.predict(test[["leaked"]])),
    "line on the leaked feature, given the feature instead": mean_squared_error(test.label, leaky.predict(test[["feature"]].rename(columns={"feature": "leaked"}))),
}

print("\n== Table 2: mean squared error on the ten test rows ==")
p("plain rule: always the average label of the training rows", f"{avg:+.2f}")
p("line on the feature: intercept / slope", f"{a:+.3f} / {b:+.3f}")
p("line on the leaked feature: intercept / slope", f"{a_leak:+.3f} / {b_leak:+.3f}")
for name in shown:
    assert round(shown[name], 2) == round(exact[name], 2)   # the rounded lines give the library's score
    p(f"{name}: MSE (three decimals)", f"{shown[name]:.2f} ({shown[name]:.3f})")
assert shown["line on the leaked feature"] < shown["plain rule"] / 2    # the post says "less than half"

print(f"\n== the row of {day(d)}: two predictions ==")
pred, pred_leak = a + b * test.feature[d], a_leak + b_leak * test.leaked[d]
p("line on the feature: prediction / miss", f"{a:+.3f} {b:+.3f} x {test.feature[d]:+.2f} = {pred:+.2f} / {test.label[d] - round(pred, 2):+.2f}")
p("line on the leaked feature: prediction / miss", f"{a_leak:+.3f} {b_leak:+.3f} x {test.leaked[d]:+.2f} = {pred_leak:+.2f} / {test.label[d] - round(pred_leak, 2):+.2f}")

print(f"\n== a new day: the row of {day(last)} ==")
p("feature / leaked feature / label", f"{table.feature[last]:+.2f} / not known / not known")

# ---------------------------------------- a step learned from rows: a scaler ----
# StandardScaler learns a mean and a standard deviation from the rows it is fitted on.
print("\n== a scaler fitted on the training rows, and on all rows ==")
on_train = StandardScaler().fit(train[["feature"]])
on_all = StandardScaler().fit(rows[["feature"]])          # the mistake: the test rows are in it
x = test.feature.iloc[0]
for name, sc, fitted in [("the training rows", on_train, train), ("all rows", on_all, rows)]:
    m, s = round(sc.mean_[0], 2), round(sc.scale_[0], 2)
    z = (x - m) / s
    assert round(z, 2) == round(sc.transform(test[["feature"]].iloc[:1])[0, 0], 2)   # the shown digits give the scaler's value
    p(f"fitted on {name}: rows / mean / standard deviation / latest row", f"{len(fitted)} / {m:+.2f} / {s:.2f} / {day(fitted.index[-1])}")
    p(f"   {day(test.index[0])}'s feature {x:+.2f} standardised", f"({x:.2f} - {m:.2f}) / {s:.2f} = {z:+.2f}")
piped = make_pipeline(StandardScaler(), LinearRegression()).fit(train[["feature"]], train.label)   # the scaler sees training rows only
wrong = LinearRegression().fit(on_all.transform(train[["feature"]]), train.label)
gap = max(np.abs(piped.predict(test[["feature"]]) - line.predict(test[["feature"]])).max(),
          np.abs(wrong.predict(on_all.transform(test[["feature"]])) - line.predict(test[["feature"]])).max())
assert gap < 1e-10
p("largest change in a test prediction of the line, with either scaler", f"{gap:.10f}")

# ------------------------------------------------------------------ chart ----
cs.apply()

# Figure 1: which closes each number of one row uses, and where the prediction is made.
fig, ax = plt.subplots(figsize=(8, 5))
days = [b2, b1, d, nxt]
ax.plot(days, px[days], "o-", ms=6, color=cs.GREY, label="Costco's close")
ax.axvline(d, color=cs.INK, lw=1, ls="--")
ax.axvspan(d, nxt + pd.Timedelta(hours=12), color=cs.INK, alpha=0.08, lw=0)
low = px[days].min()
spans = [("feature", b2, d, test.feature[d], cs.BLUE, low - 5),
         ("leaked feature", b1, nxt, test.leaked[d], cs.MAROON, low - 10),
         ("label", d, nxt, test.label[d], cs.GREEN, low - 15)]
for name, start, end, value, colour, y in spans:
    ax.plot([start, end], [y, y], "|-", ms=10, mew=2, lw=2, color=colour, label="_")
    # every label ends where its bar ends, so the feature's text stays left of the dashed line
    ax.text(end - pd.Timedelta(hours=3), y + 0.8,
            minus(f"{name} {value:+.2f}%: closes of {day(start)} and {day(end)}"), fontsize=9, ha="right", gid="chart-note")
ax.text(d - pd.Timedelta(hours=3), px[nxt] + 1, "the prediction is made\nat this close", fontsize=9, ha="right", va="top", gid="chart-note")
ax.text(d + pd.Timedelta(hours=3), px[nxt] + 1, f"not known at the close of {day(d)}", fontsize=9, va="top", gid="chart-note")
ax.set_xticks(days)
ax.set_xticklabels([f"{day(t)}" for t in days])
ax.set_xlim(b2 - pd.Timedelta(hours=12), nxt + pd.Timedelta(hours=12))
ax.set_ylim(low - 18, px[nxt] + 3)
ax.set_xlabel("Trading day, 2026")
ax.set_ylabel("Costco's close ($)")
cs.title(ax, f"The row of {day(d)}: the closes behind its feature, its leaked feature and its label")
cs.save(fig, OUT / "timestamps.svg")
