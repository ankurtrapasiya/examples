# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and chart for the post "Bagging: many copies of a model, averaged".

One company: Apple (AAPL). Each row is one trading day: its feature is that day's return and its
label is the next trading day's return, both in percent to two decimals. Bagging is scikit-learn's
BaggingRegressor with its defaults (ten fully grown DecisionTreeRegressor trees, each on a
bootstrap sample); the script only reads which rows each tree drew and what it predicts. The loops
over days refit fixed models on other rows, which is the measurement, not a search.
Prices: one year of closes, adjusted for dividends, to 5 October 2026, the last trading day before
the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in
prices.csv next to this file, so the numbers never move.
Run:  uv run examples/bagging/bagging.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("bagging")
N, K = 10, 5          # ten rows in a training set, five training sets before each day


def p(label, value):
    print(f"{label:<74} {value}")


# Fixed methods: the plain rule, a straight line, one fully grown tree, and each bagged with the defaults.
METHODS = {
    "average guess": lambda: DummyRegressor(),
    "straight line": lambda: LinearRegression(),
    "bagged lines": lambda: BaggingRegressor(LinearRegression(), random_state=0),
    "fully grown tree": lambda: DecisionTreeRegressor(random_state=0),
    "bagged trees": lambda: BaggingRegressor(random_state=0),       # default: ten trees, bootstrap samples
}

day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")

# Prices to the cent and returns to two decimals, as the post's table shows them.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["AAPL"]
ret = ((px / px.shift(1) - 1) * 100).round(2)
rows = pd.DataFrame({"close": px, "feature": ret, "label": ret.shift(-1)}).dropna()   # rows with a label


def runs(i):
    """The K training sets for row i: run 1 is the ten rows just before it, run 2 the ten before those."""
    return [rows.iloc[i - k * N:i - (k - 1) * N] for k in range(1, K + 1)]


def fit(method, run):
    return METHODS[method]().fit(run[["feature"]], run.label)


def predict(model, x):
    return model.predict(pd.DataFrame({"feature": [x]}))[0]


# ------------------------------------------------------------- Table 1 ----
print(f"scikit-learn {sklearn.__version__}")
print("== Table 1: close in dollars, feature and label in percent ==")
i0 = len(rows) - 1                      # the day to predict: the last row with a label
d0 = rows.index[i0]
train = runs(i0)[0]
before = px.index[px.index.get_loc(train.index[0]) - 1]
p(f"{day(before)}: close (the day before the ten rows)", f"{px[before]:.2f}")
for d in list(train.index) + [d0]:
    p(f"{day(d)}: close / feature / label", f"{rows.close[d]:.2f} / {rows.feature[d]:+.2f} / {rows.label[d]:+.2f}")
last = px.index[-1]
p(f"{day(last)}: close / feature", f"{px[last]:.2f} / {ret[last]:+.2f}")
prev = px.index[px.index.get_loc(d0) - 1]
p(f"{day(d0)}: feature = {day(d0)} close / {day(prev)} close - 1", f"{px[d0]:.2f} / {px[prev]:.2f} - 1 = {(px[d0] / px[prev] - 1) * 100:+.2f}%")
p(f"{day(d0)}: label = {day(last)} close / {day(d0)} close - 1", f"{px[last]:.2f} / {px[d0]:.2f} - 1 = {(px[last] / px[d0] - 1) * 100:+.2f}%")
x0, y0 = rows.feature[d0], rows.label[d0]

# ------------------------------------------- one tree on the ten rows ----
print("\n== one fully grown tree on the ten rows ==")
tree = fit("fully grown tree", train)
p(f"prediction for {day(d0)}", f"{predict(tree, x0):+.2f}")
leaf = tree.apply(pd.DataFrame({"feature": [x0]}))[0]
in_leaf = train[tree.apply(train[["feature"]]) == leaf]
p("training rows in the leaf that answers: day, feature, label",
  ", ".join(f"{day(d)} {in_leaf.feature[d]:+.2f} {in_leaf.label[d]:+.2f}" for d in in_leaf.index))

# ------------------------------------------------- Table 2: one bootstrap sample ----
print("\n== Table 2: the rows tree 1 of the bag drew ==")
bag = fit("bagged trees", train)
p("bag: number of trees / estimator", f"{len(bag.estimators_)} / {type(bag.estimators_[0]).__name__}")
s1 = bag.estimators_samples_[0]
p("tree 1: row positions drawn, in draw order (0 = first row)", list(map(int, s1)))
counts = pd.Series(np.bincount(s1, minlength=N), index=train.index)
for d in train.index:
    p(f"tree 1, {day(d)}: times drawn", int(counts[d]))
p("tree 1: draws / distinct rows / rows left out", f"{len(s1)} / {(counts > 0).sum()} / {(counts == 0).sum()}")
assert len(s1) == N and counts.sum() == N

# ------------------------------------------------- the share left out ----
print("\n== the share of rows a bootstrap sample leaves out ==")
p("chance a row is missed by one draw of ten: 1 - 1/10", f"{1 - 1 / N:.1f}")
for n in [10, 100, 1000, 10_000]:
    p(f"(1 - 1/n)^n for n = {n:,}", f"{(1 - 1 / n) ** n:.4f}")
p("1/e", f"{np.exp(-1):.4f}")
left = [N - len(set(s)) for s in bag.estimators_samples_]
p("rows left out by trees 1 to 10", left)
p("rows left out, all ten trees / out of / share", f"{sum(left)} / {N * len(left)} / {sum(left) / (N * len(left)):.2f}")

# ------------------------------------------------- Table 3: ten trees, one average ----
print(f"\n== Table 3: each tree's prediction for {day(d0)} (feature {x0:+.2f}) ==")
preds = np.array([e.predict(np.array([[x0]]))[0] for e in bag.estimators_])
for k, (s, pr) in enumerate(zip(bag.estimators_samples_, preds), 1):
    p(f"tree {k}: distinct rows / left out / prediction", f"{len(set(s))} / {N - len(set(s))} / {pr:+.2f}")
p("sum of the ten predictions / average", f"{preds.sum():+.2f} / {preds.mean():+.3f}")
p("BaggingRegressor.predict", f"{predict(bag, x0):+.3f}")
p("predictions: lowest / highest / how many of each value",
  f"{preds.min():+.2f} / {preds.max():+.2f} / " + ", ".join(f"{v:+.2f} x{c}" for v, c in zip(*np.unique(preds.round(2), return_counts=True))))
assert abs(predict(bag, x0) - preds.mean()) < 1e-12
assert round(preds.round(2).sum(), 2) == round(preds.sum(), 2)
p(f"label ({day(last)}'s return)", f"{y0:+.2f}")
p("miss = label - prediction: one tree / the bag", f"{y0 - predict(tree, x0):+.2f} / {y0 - preds.mean():+.2f}")
for k in range(len(preds)):
    e, s = bag.estimators_[k], bag.estimators_samples_[k]
    lf = e.apply(np.array([[x0]]))[0]
    drawn = train.iloc[sorted(set(s))]
    ans = drawn[e.apply(drawn[["feature"]].values) == lf]
    p(f"tree {k + 1}: drawn rows in the leaf that answers", ", ".join(f"{day(d)} {ans.feature[d]:+.2f} {ans.label[d]:+.2f}" for d in ans.index))
# Table 3's draw columns: the three training days with the highest features, in date order.
high3 = train.feature.nlargest(3).index.sort_values()
p("the three highest features: day, feature", ", ".join(f"{day(d)} {train.feature[d]:+.2f}" for d in high3))
for k, s in enumerate(bag.estimators_samples_, 1):
    drew = np.bincount(s, minlength=N)
    p(f"tree {k}: times drawn, " + ", ".join(day(d) for d in high3), " / ".join(str(drew[train.index.get_loc(d)]) for d in high3))
top = in_leaf.index[0]                   # the row the single tree answers from
p(f"trees whose sample drew {day(top)} (feature {train.feature[top]:+.2f})", [k + 1 for k, s in enumerate(bag.estimators_samples_) if train.index.get_loc(top) in s])

# ------------------------------------------------- out-of-bag on the ten rows ----
print("\n== out-of-bag on the ten rows ==")
oob_bag = BaggingRegressor(oob_score=True, random_state=0).fit(train[["feature"]].values, train.label.values)
assert all((a == b).all() for a, b in zip(oob_bag.estimators_samples_, bag.estimators_samples_))
r = 0                                    # the first training row
dr = train.index[r]
outs = [k for k, s in enumerate(bag.estimators_samples_) if r not in s]
op = [bag.estimators_[k].predict(np.array([[train.feature.iloc[r]]]))[0] for k in outs]
p(f"{day(dr)}: feature / label", f"{train.feature.iloc[r]:+.2f} / {train.label.iloc[r]:+.2f}")
p(f"{day(dr)}: trees that left it out", [k + 1 for k in outs])
p(f"{day(dr)}: their predictions", " ".join(f"{v:+.2f}" for v in op))
p(f"{day(dr)}: sum / out-of-bag prediction (library)", f"{sum(op):+.2f} / {np.mean(op):+.3f} ({oob_bag.oob_prediction_[r]:+.3f})")
p(f"{day(dr)}: miss", f"{train.label.iloc[r] - np.mean(op):+.3f}")
assert abs(np.mean(op) - oob_bag.oob_prediction_[r]) < 1e-12

# --------------------------------------- Table 4: five training sets ----
print(f"\n== Table 4: five training sets of ten rows, prediction for {day(d0)} ==")
table4 = {m: np.array([predict(fit(m, rr), x0) for rr in runs(i0)]) for m in ["fully grown tree", "bagged trees"]}
for k, rr in enumerate(runs(i0), 1):
    p(f"run {k}: {day(rr.index[0])} to {day(rr.index[-1])}: one tree / bagged trees",
      " / ".join(f"{table4[m][k - 1]:+.2f}" for m in table4))
for m in table4:
    v = table4[m].round(2)
    p(f"{m}: lowest / highest / range", f"{v.min():+.2f} / {v.max():+.2f} / {v.max() - v.min():.2f}")
    p(f"{m}: sum / average", f"{v.sum():+.2f} / {v.mean():+.3f}")
    p(f"{m}: squared distances from the average", " ".join(f"{s:.4f}" for s in (v - v.mean()) ** 2))
    p(f"{m}: variance", f"{((v - v.mean()) ** 2).sum():.4f} / 5 = {v.var():.2f}")

# ------------------------------------------------------------ the year ----
print("\n== the year: every day with five runs of ten rows before it ==")
days = range(K * N, len(rows))
p("days / first / last", f"{len(days)} / {rows.index[days[0]]:%d %B %Y} / {rows.index[days[-1]]:%d %B %Y}")
year = {}
for m in METHODS:
    test, var = [], []
    for i in days:
        x, y = rows.feature.iloc[i], rows.label.iloc[i]
        pr = np.array([predict(fit(m, rr), x) for rr in runs(i)])
        test.append(np.mean((y - pr) ** 2))   # average squared miss of the five predictions
        var.append(pr.var())                  # spread of the five predictions for this day
    year[m] = dict(test=np.mean(test), var=np.mean(var))
    p(f"{m}: test error / variance", f"{year[m]['test']:.2f} / {year[m]['var']:.2f}")
for a, b in [("fully grown tree", "bagged trees"), ("straight line", "bagged lines")]:
    p(f"{b} minus {a}: test error / variance",
      f"{round(year[b]['test'], 2) - round(year[a]['test'], 2):+.2f} / {round(year[b]['var'], 2) - round(year[a]['var'], 2):+.2f}")
p("bagged trees' variance / the tree's", f"{year['bagged trees']['var'] / year['fully grown tree']['var']:.2f}")

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 3.8))
for yrow, (m, colour, name) in enumerate([("bagged trees", cs.MAROON, "ten bagged trees, averaged"),
                                          ("fully grown tree", cs.BLUE, "one fully grown tree")]):
    v = table4[m].round(2)
    ax.scatter(v, [yrow] * K, color=colour, s=50, zorder=3, label=f"{name}: one training set")
    ax.scatter([v.mean()], [yrow], marker="|", s=500, color=colour, zorder=4, label=f"_{m} average")
    cs.note(ax, minus(f"average {v.mean():+.2f}; variance {v.var():.2f}"), (v.mean(), yrow + 0.12), (-150, 22), dot=False)
ax.axvline(y0, color=cs.GREY, lw=1.5, ls="--", label=minus(f"the label: {day(last)} closed {y0:+.2f}%"))
ax.set_yticks([0, 1], ["Ten bagged\ntrees", "One fully\ngrown tree"])
ax.set_ylim(-0.7, 1.7)
ax.set_xlim(-3, 1.5)
ax.set_xlabel(f"Prediction for {day(last)}'s return (%)")
cs.title(ax, f"Five training sets, five predictions for {day(last)}")
ax.legend()
cs.save(fig, OUT / "five-predictions.svg")
