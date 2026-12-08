# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and chart for the post "Scoring a model".

One company: Nvidia (NVDA). Each row is one trading day. The feature is that day's return; the
label is the next day's return (a number) or whether the next day closed up or down (a class).
Two library models with fixed settings, a straight line and a logistic regression, are trained
on the earlier rows and scored on the last ten rows with sklearn.metrics.
Prices: one year of adjusted closes to 30 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/scoring-a-model/scoring.py
The post's numbers come from numpy 2.5.4, pandas 3.0.6, matplotlib 3.11.2 and scikit-learn 1.9.1.
"""
import sys
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score, root_mean_squared_error)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("scoring-a-model")
TEST_DAYS = 10


def p(label, value):
    print(f"{label:<74} {value}")


day = lambda d: f"{d.day} {d:%b}"

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NVDA"]
ret = ((px / px.shift(1) - 1) * 100).round(2)            # each day's return in percent, two decimals as shown
rows = pd.DataFrame({"close": px, "ret": ret, "next_ret": ret.shift(-1)}).dropna()
assert (rows.next_ret != 0).all()                        # no flat day, so up and down cover every row
rows["up"] = (rows.next_ret > 0).astype(int)             # 1 = the next day closed up

# Earlier days train, the last ten days test: split by date, never shuffled.
train, test = rows.iloc[:-TEST_DAYS], rows.iloc[-TEST_DAYS:]
X_train, X_test = train[["ret"]], test[["ret"]]

# ------------------------------------------------------- Table 1 and the split ----
print("== Table 1: close in dollars, returns in percent, next day's class ==")
before, after = px.index[px.index.get_loc(test.index[0]) - 1], px.index[-1]
p(f"{day(before)}: close (the day before the ten rows)", f"{px[before]:.2f}")
for d, r in test.iterrows():
    p(f"{day(d)}: close / return / next return / next day", f"{r.close:.2f} / {r.ret:+.2f} / {r.next_ret:+.2f} / {'up' if r.up else 'down'}")
p(f"{day(after)}: close / return (no next day in the data)", f"{px[after]:.2f} / {ret[after]:+.2f}")
d0 = test.index[0]
p(f"{day(d0)}: next return = next close / close - 1", f"{px[rows.index[rows.index.get_loc(d0) + 1]]:.2f} / {px[d0]:.2f} - 1 = {(px[rows.index[rows.index.get_loc(d0) + 1]] / px[d0] - 1) * 100:+.2f}%")
p("ten rows: labelled up / down", f"{test.up.sum()} / {TEST_DAYS - test.up.sum()}")
p("rows in the year (a return and a next day)", len(rows))
p("training rows: number / first day / last day", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows: number / first day / last day", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("training rows: labelled up / down", f"{train.up.sum()} / {len(train) - train.up.sum()}")

# ---------------------------------------------------- a number: the regression ----
reg = LinearRegression().fit(X_train, train.next_ret)
average = DummyRegressor(strategy="mean").fit(X_train, train.next_ret)
label = test.next_ret
pred = pd.Series(reg.predict(X_test), index=test.index).round(2)
guess = round(average.predict(X_test)[0], 2)
miss, miss_g = (label - pred).round(2), (label - guess).round(2)

print("\n== Table 2: the line on the ten test rows (percent) ==")
p("average guess (mean label of the training rows)", f"{average.predict(X_test)[0]:+.4f} -> {guess:+.2f}")
for d in test.index:
    p(f"{day(d)}: label / prediction / miss / size / squared", f"{label[d]:+.2f} / {pred[d]:+.2f} / {miss[d]:+.2f} / {abs(miss[d]):.2f} / {miss[d] ** 2:.4f}")
sa, ss = miss.abs().sum(), (miss ** 2).sum()
sa_g, ss_g = miss_g.abs().sum(), (miss_g ** 2).sum()
mae, mse = sa / TEST_DAYS, ss / TEST_DAYS
mae_g, mse_g = sa_g / TEST_DAYS, ss_g / TEST_DAYS
p("line: sum of sizes / MAE", f"{sa:.2f} / {mae:.3f}")
p("line: sum of squares / MSE / RMSE", f"{ss:.4f} / {mse:.4f} / {np.sqrt(mse):.3f}")
p("average guess: sum of sizes / MAE", f"{sa_g:.2f} / {mae_g:.3f}")
p("average guess: sum of squares / MSE / RMSE", f"{ss_g:.4f} / {mse_g:.4f} / {np.sqrt(mse_g):.3f}")
# the library, on the same two-decimal labels and predictions
lib = mean_absolute_error(label, pred), mean_squared_error(label, pred), root_mean_squared_error(label, pred)
lib_g = [f(label, np.full(TEST_DAYS, guess)) for f in (mean_absolute_error, mean_squared_error, root_mean_squared_error)]
p("sklearn.metrics, line: MAE / MSE / RMSE", " / ".join(f"{v:.3f}" for v in lib))
p("sklearn.metrics, average guess: MAE / MSE / RMSE", " / ".join(f"{v:.3f}" for v in lib_g))
assert np.allclose(lib, (mae, mse, np.sqrt(mse))) and np.allclose(lib_g, (mae_g, mse_g, np.sqrt(mse_g)))
unr = mean_absolute_error(test.next_ret, reg.predict(X_test)), root_mean_squared_error(test.next_ret, reg.predict(X_test))
p("line, predictions not rounded: MAE / RMSE", f"{unr[0]:.3f} / {unr[1]:.3f}")
big = miss.abs().idxmax()
p(f"largest miss: day / miss / size share of sum / squared share of sum", f"{day(big)} / {miss[big]:+.2f} / {abs(miss[big]) / sa:.1%} / {miss[big] ** 2 / ss:.1%}")
small = miss.abs().idxmin()
p(f"smallest miss: day / miss / size share / squared share", f"{day(small)} / {miss[small]:+.2f} / {abs(miss[small]) / sa:.1%} / {miss[small] ** 2 / ss:.1%}")
p(f"{day(big)} vs {day(small)}: ratio of sizes / ratio of squares", f"{abs(miss[big] / miss[small]):.1f} / {(miss[big] / miss[small]) ** 2:.1f}")
# what if the largest miss doubled: MAE and RMSE after
m2 = miss.copy(); m2[big] = 2 * miss[big]
p(f"if {day(big)}'s miss were doubled: MAE / RMSE", f"{m2.abs().mean():.3f} / {np.sqrt((m2 ** 2).mean()):.3f}")

# ------------------------------------------------- a class: the classifier ----
clf = LogisticRegression(random_state=0).fit(X_train, train.up)
common = DummyClassifier(strategy="most_frequent").fit(X_train, train.up)
assert list(clf.classes_) == [0, 1]
p_up = pd.Series(clf.predict_proba(X_test)[:, 1], index=test.index) * 100
said = pd.Series(clf.predict(X_test), index=test.index)
assert (said == (p_up > 50).astype(int)).all() and (p_up.round(1) != 50).all()
assert p_up.round(1).nunique() == TEST_DAYS               # no two rows tie at one decimal
name = {(1, 1): "true positive", (0, 1): "false negative", (1, 0): "false positive", (0, 0): "true negative"}

print("\n== Table 3: the classifier on the ten test rows ==")
for d in test.index:
    p(f"{day(d)}: label / probability of up / said / outcome",
      f"{'up' if test.up[d] else 'down'} / {p_up[d]:.1f}% / {'up' if said[d] else 'down'} / {name[(said[d], test.up[d])]}")
p("plain rule (most frequent training class)", "up" if common.predict(X_test)[0] else "down")


def rates(who, y_pred):
    tn, fp, fn, tp = confusion_matrix(test.up, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(test.up, y_pred)
    rec = recall_score(test.up, y_pred, zero_division=0)
    spec = tn / (tn + fp)
    prec = precision_score(test.up, y_pred, zero_division=0)
    assert acc == (tp + tn) / TEST_DAYS and rec == tp / (tp + fn)
    p(f"{who}: TP / FN / FP / TN", f"{tp} / {fn} / {fp} / {tn}")
    p(f"{who}: accuracy / recall / specificity / precision",
      f"{acc:.0%} / {tp}/{tp + fn} = {rec:.1%} / {tn}/{tn + fp} = {spec:.1%} / " + (f"{tp}/{tp + fp} = {prec:.1%}" if tp + fp else "none said up"))


print("\n== Table 4: four outcomes and their rates ==")
rates("classifier", said)
rates("always up", np.ones(TEST_DAYS, dtype=int))
rates("plain rule, always down", common.predict(X_test))
assert ((p_up - 49.2).abs() > 0.1).all()                   # no row sits near the second threshold
rates("classifier, threshold 49.2%", (p_up > 49.2).astype(int))

print("\n== AUC: pairs of one up row and one down row ==")
ups, downs = p_up[test.up == 1], p_up[test.up == 0]
pairs = list(product(ups.index, downs.index))
right = sum(ups[u] > downs[v] for u, v in pairs)
for v in downs.index:
    p(f"down row {day(v)} ({downs[v]:.1f}%): up rows with a higher probability", f"{(ups > downs[v]).sum()} of {len(ups)}")
p("pairs / ranked right / share", f"{len(pairs)} / {right} / {right / len(pairs):.3f}")
auc = roc_auc_score(test.up, p_up / 100)
p("sklearn.metrics.roc_auc_score", f"{auc:.3f}")
assert abs(auc - right / len(pairs)) < 1e-12
p("highest probability on the ten rows: day / label", f"{day(p_up.idxmax())} / {'up' if test.up[p_up.idxmax()] else 'down'}")

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4))
order = p_up.sort_values()
for lab, yv, marker, colour, text in [(1, 1, "^", cs.BLUE, "the next day closed up"), (0, 0, "v", cs.MAROON, "the next day closed down")]:
    s = order[test.up[order.index] == lab]
    ax.plot(s, np.full(len(s), yv), marker, ms=10, color=colour, label=text, ls="none")
ax.axvline(50, color=cs.INK, lw=0.9, ls="--")
ax.text(50.03, 0.5, "threshold 50%:\nright of it, the model says up", fontsize=9, va="center", gid="chart-note")
for v in downs.index:
    cs.note(ax, f"{day(v)}: {(ups > downs[v]).sum()} of {len(ups)}\nup rows to its right", (downs[v], 0), (0, -30), dot=False)
ax.set_yticks([0, 1])
ax.set_yticklabels(["down", "up"])
ax.set_ylim(-1.1, 1.6)
ax.set_xlim(order.min() - 0.3, order.max() + 0.3)
ax.set_xlabel("Predicted probability that the next day closes up (%)")
ax.set_ylabel("The next day's class")
cs.title(ax, "Ten test rows of Nvidia, placed by the probability the model gave")
ax.legend()
cs.save(fig, OUT / "ten-probabilities.svg")
