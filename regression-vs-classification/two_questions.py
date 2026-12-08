# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "scikit-learn", "matplotlib"]
# ///
"""Numbers and charts for the post "Regression vs classification: predicting a number or a class".

One company: Google (GOOGL). Each row is one trading day. The feature is that day's return.
The same rows get two labels, both made from the next day's return:
  regression:     the next day's return itself            (a number)
  classification: whether the next day closed up or down  (a class)
Prices: one year of adjusted closes to 4 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/regression-vs-classification/two_questions.py
The post's numbers come from numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2 and scikit-learn 1.9.1.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("regression-vs-classification")
TEST_DAYS = 10


def p(label, value):
    print(f"{label:<74} {value}")


day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["GOOGL"]
ret = (px / px.shift(1) - 1) * 100                      # each day's change from the close before, in percent
rows = pd.DataFrame({"close": px, "ret": ret, "next_ret": ret.shift(-1)}).dropna()   # the last day has no next day
assert (rows.next_ret != 0).all()                       # no day is flat, so two classes cover every row
rows["next_day"] = np.where(rows.next_ret > 0, "up", "down")

# Earlier days train, the last ten days test: split by date, never shuffled.
train, test = rows.iloc[:-TEST_DAYS], rows.iloc[-TEST_DAYS:]
X_train, X_test = train[["ret"]], test[["ret"]]

# ------------------------------------------------- the rows of the table ----
print("== Table 1: close in dollars, returns in percent, and the two labels ==")
before, after = px.index[px.index.get_loc(test.index[0]) - 1], px.index[-1]
p(f"{day(before)}: close (the day before the ten rows)", f"{px[before]:.2f}")
for d, r in test.iterrows():
    p(f"{day(d)}: close / return / next day's return / next day", f"{r.close:.2f} / {r.ret:+.2f} / {r.next_ret:+.2f} / {r.next_day}")
p(f"{day(after)}: close / return (the day after the ten rows, no label)", f"{px[after]:.2f} / {ret[after]:+.2f}")
d = pd.Timestamp("2026-08-28")
nxt = rows.index[rows.index.get_loc(d) + 1]
p(f"{day(d)}: close the day before / close / return", f"{px[rows.index[rows.index.get_loc(d) - 1]]:.2f} / {px[d]:.2f} / {rows.ret[d]:+.2f}")
p(f"{day(d)}: next trading day / its close / the two labels", f"{day(nxt)} / {px[nxt]:.2f} / {rows.next_ret[d]:+.2f} and {rows.next_day[d]}")
down = test[test.next_day == "down"].next_ret
p("ten rows: labelled up / down", f"{(test.next_day == 'up').sum()} / {(test.next_day == 'down').sum()}")
p("ten rows: smallest and largest fall with the label down", f"{down.max():+.2f} ({day(down.idxmax())}) / {down.min():+.2f} ({day(down.idxmin())})")

print("\n== the split ==")
p("rows in the year (days with a return and a next day)", len(rows))
p("training rows: number / first day / last day", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows: number / first day / last day", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("training rows: average next-day return (percent)", f"{train.next_ret.mean():+.4f}")
up_train = (train.next_day == "up").sum()
p("training rows: labelled up / down / share up", f"{up_train} / {len(train) - up_train} / {up_train / len(train):.1%}")

# ------------------------------------------------------------ regression ----
# The label is a number. A straight line, and the plain comparison: always the training average.
reg = LinearRegression().fit(X_train, train.next_ret)
average = DummyRegressor(strategy="mean").fit(X_train, train.next_ret)
assert abs(average.predict(X_test)[0] - train.next_ret.mean()) < 1e-12

# The post works with two decimals, as its table shows them: label minus prediction is the miss.
label = test.next_ret.round(2)
pred = pd.Series(reg.predict(X_test), index=test.index).round(2)
guess = pd.Series(average.predict(X_test), index=test.index).round(2)
miss, miss_avg = (label - pred).round(2), (label - guess).round(2)

print("\n== Table 2: regression on the ten test rows (percent) ==")
p("fitted line: next day's return = intercept + slope x the day's return", f"{reg.intercept_:+.3f} {reg.coef_[0]:+.3f}")
for d in test.index:
    p(f"{day(d)}: label / line's prediction, miss / average's prediction, miss",
      f"{label[d]:+.2f} / {pred[d]:+.2f} {miss[d]:+.2f} / {guess[d]:+.2f} {miss_avg[d]:+.2f}")
ss, ss_avg = (miss ** 2).sum(), (miss_avg ** 2).sum()
mse, mse_avg = round(ss, 2) / TEST_DAYS, round(ss_avg, 2) / TEST_DAYS
p("the line: sum of squared misses / divided by 10 = mean squared error", f"{ss:.2f} / {mse:.2f}")
p("always the average: sum of squared misses / mean squared error", f"{ss_avg:.2f} / {mse_avg:.2f}")
exact = mean_squared_error(test.next_ret, reg.predict(X_test)), mean_squared_error(test.next_ret, average.predict(X_test))
p("the same two errors without rounding the labels and predictions first", f"{exact[0]:.3f} / {exact[1]:.3f}")
assert abs(mse - exact[0]) < 0.01 and abs(mse_avg - exact[1]) < 0.01   # two decimals change little
big, small = pd.Timestamp("2026-08-28"), pd.Timestamp("2026-08-24")    # the two days the post reads
assert miss.abs().idxmax() == big
p(f"{day(big)}: miss / squared / share of the sum of squares", f"{miss[big]:+.2f} / {miss[big] ** 2:.2f} / {miss[big] ** 2 / ss:.0%}")
p(f"{day(small)}: miss / squared", f"{miss[small]:+.2f} / {miss[small] ** 2:.2f}")
p(f"{day(big)}'s miss is this many times the size of {day(small)}'s", f"{abs(miss[big] / miss[small]):.1f}")
what_if = -5.00                                         # a made-up label for the question at the end of the post
miss_if = round(what_if - pred[big], 2)
ss_if = round(ss, 2) - round(miss[big] ** 2, 2) + round(miss_if ** 2, 2)
p(f"if the label of {day(big)} were {what_if:+.2f}: miss / squared / new sum / new MSE", f"{miss_if:+.2f} / {miss_if ** 2:.2f} / {ss_if:.2f} / {ss_if / TEST_DAYS:.2f}")

# -------------------------------------------------------- classification ----
# The label is a class. A logistic regression, and the plain comparison: always the more common class.
clf = LogisticRegression(random_state=0).fit(X_train, train.next_day)
common = DummyClassifier(strategy="most_frequent", random_state=0).fit(X_train, train.next_day)
assert list(clf.classes_) == ["down", "up"]
p_up = pd.Series(clf.predict_proba(X_test)[:, 1], index=test.index) * 100     # probability of "up", in percent
said = pd.Series(clf.predict(X_test), index=test.index)
said_common = pd.Series(common.predict(X_test), index=test.index)
assert (said == np.where(p_up > 50, "up", "down")).all()     # the class is the side of 50% the probability is on
assert (p_up.round(0) != 50).all()                           # no probability rounds to the threshold in the table

print("\n== Table 3: classification on the ten test rows ==")
for d in test.index:
    p(f"{day(d)}: label / probability of up / prediction / right or wrong",
      f"{test.next_day[d]} / {p_up[d]:.0f}% / {said[d]} / {'right' if said[d] == test.next_day[d] else 'wrong'}")
wrong, wrong_common = (said != test.next_day).sum(), (said_common != test.next_day).sum()
p("lowest / highest probability of up on the ten rows", f"{p_up.min():.0f}% / {p_up.max():.0f}%")
p("the classifier: predicted up / down", f"{(said == 'up').sum()} / {(said == 'down').sum()}")
p("the classifier: wrong / error rate", f"{wrong} of {TEST_DAYS} / {wrong / TEST_DAYS:.0%}")
p("always the more common training class: the class / wrong / error rate", f"{said_common.iloc[0]} / {wrong_common} of {TEST_DAYS} / {wrong_common / TEST_DAYS:.0%}")
assert (said_common == "up").all() and said[big] == said[small] == "up" and test.next_day[big] == test.next_day[small] == "down"
p(f"{day(small)} and {day(big)}: label / prediction, and the next day's return", f"down / up on both; {label[small]:+.2f} and {label[big]:+.2f}")

# ----------------------------------------------------------------- charts ----
cs.apply()


def day_axis(ax):
    """One tick for each of the ten rows. A weekend leaves a gap on a date axis, so only the first
    day and the first day of a month carry the month."""
    ax.set_xticks(test.index)
    ax.set_xticklabels([day(d) if i == 0 or d.month != test.index[i - 1].month else str(d.day) for i, d in enumerate(test.index)])
    ax.set_xlim(test.index[0] - pd.Timedelta(days=1), test.index[-1] + pd.Timedelta(days=1))
    ax.set_xlabel("Day of the row, 2026")


fig, ax = plt.subplots(figsize=(8, 4.8))
day_axis(ax)
ax.vlines(test.index, label, pred, color=cs.GREY, lw=1.5, label="_")
ax.plot(test.index, label, "o", ms=7, color=cs.MAROON, label="label: the next day's return")
ax.plot(test.index, pred, "D", ms=6, color=cs.BLUE, label="prediction of the fitted line")
cs.note(ax, minus(f"{day(small)}: miss {miss[small]:+.2f}"), (small, (label[small] + pred[small]) / 2), (-12, -26), dot=False)
cs.note(ax, minus(f"{day(big)}: miss {miss[big]:+.2f}"), (big, label[big] + 0.3), (-14, 0), dot=False)
ax.set_ylim(-2.6, 2.6)
ax.set_ylabel("Next day's return (%)")
cs.title(ax, "Regression on ten days of Google: each miss is a distance")
ax.legend()
cs.save(fig, OUT / "misses.svg")

fig, ax = plt.subplots(figsize=(8, 4.8))
day_axis(ax)
is_up, right = test.next_day == "up", said == test.next_day
ax.axhline(50, color=cs.INK, lw=0.8, ls="--")
ax.text(test.index[0] - pd.Timedelta(hours=14), 50.25, "above 50%: the prediction is up", fontsize=9, gid="chart-note")
# shape = the label, filled = the prediction is right, so colour is never the only cue
for mask, marker, colour, text in [(is_up, "^", cs.BLUE, "label up"), (~is_up, "v", cs.MAROON, "label down")]:
    ax.plot(test.index[mask & right], p_up[mask & right], marker, ms=8, color=colour, label=f"{text}, prediction right")
    ax.plot(test.index[mask & ~right], p_up[mask & ~right], marker, ms=8, color=colour, mfc="none", mew=1.6, label=f"{text}, prediction wrong")
cs.note(ax, f"{day(small)}: one wrong prediction", (small, p_up[small]), (0, 22), dot=False)
cs.note(ax, f"{day(big)}: one wrong prediction", (big, p_up[big]), (0, 22), dot=False)
ax.set_ylim(44, 57)
ax.set_ylabel("Predicted probability of up (%)")
cs.title(ax, "Classification on the same ten days: each prediction is right or wrong")
ax.legend()
cs.save(fig, OUT / "right-or-wrong.svg")
