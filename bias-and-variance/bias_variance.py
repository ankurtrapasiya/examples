# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and charts for the post "Bias and variance: where a model's errors come from".

One company: Google (GOOGL). Each row is one trading day: its feature is that day's return and
its label is the next trading day's return, both in percent to two decimals. The true pattern
behind prices is unknown, so bias cannot be measured; what can be measured is variance: train
the same method on several training sets and see how much its prediction for one day moves.
The training sets are runs of ten rows, one before the other. Every model is a scikit-learn
estimator with fixed settings; the loops below refit it on other rows, which is the
measurement, not a search that chooses a model.
Prices: one year of closes, adjusted for share splits and dividends, to 29 September 2026, the
last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/bias-and-variance/bias_variance.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("bias-and-variance")
N, K = 10, 5          # ten rows in a training set, five training sets before each day


def p(label, value):
    print(f"{label:<74} {value}")


# Methods from the least flexible to the most: the average guess, then deeper and deeper trees.
METHODS = {
    "average guess": lambda: DummyRegressor(),                                   # always the training mean
    "tree, depth 1": lambda: DecisionTreeRegressor(max_depth=1, random_state=0),
    "tree, depth 2": lambda: DecisionTreeRegressor(max_depth=2, random_state=0),
    "tree, depth 3": lambda: DecisionTreeRegressor(max_depth=3, random_state=0),
    "fully grown tree": lambda: DecisionTreeRegressor(random_state=0),           # no depth limit (default)
}

day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")

# Prices to the cent and returns to two decimals, as the post's table shows them.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["GOOGL"]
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
run1 = runs(i0)[0]
before = px.index[px.index.get_loc(run1.index[0]) - 1]
p(f"{day(before)}: close (the day before the ten rows)", f"{px[before]:.2f}")
for d in list(run1.index) + [d0]:
    p(f"{day(d)}: close / feature / label", f"{rows.close[d]:.2f} / {rows.feature[d]:+.2f} / {rows.label[d]:+.2f}")
last = px.index[-1]
p(f"{day(last)}: close / feature / label", f"{px[last]:.2f} / {ret[last]:+.2f} / not known on the post's date")
prev = px.index[px.index.get_loc(d0) - 1]
p(f"{day(d0)}: close the day before / that day / feature", f"{px[prev]:.2f} / {px[d0]:.2f} / {(px[d0] / px[prev] - 1) * 100:+.2f}%")
p(f"{day(d0)}: label = {day(last)} close / {day(d0)} close - 1", f"{px[last]:.2f} / {px[d0]:.2f} - 1 = {(px[last] / px[d0] - 1) * 100:+.2f}%")

# --------------------------------------------- run 1: training error ----
print("\n== the ten rows of Table 1 as one training set ==")
for m in ["average guess", "fully grown tree"]:
    model = fit(m, run1)
    train_mse = np.mean((model.predict(run1[["feature"]]) - run1.label) ** 2)
    p(f"{m}: mean squared error on its ten training rows", f"{train_mse:.2f}")
full1 = fit("fully grown tree", run1)
p("fully grown tree on the ten rows: depth / leaves", f"{full1.get_depth()} / {full1.get_n_leaves()}")
p("average of the ten labels (the average guess)", f"{run1.label.mean():.3f}")

# ------------------------------------------- Table 2: five training sets ----
print(f"\n== Table 2: five training sets of ten rows, each method's prediction for {day(d0)} ==")
x0, y0 = rows.feature[d0], rows.label[d0]
table2 = {}
for m in METHODS:
    table2[m] = [predict(fit(m, r), x0) for r in runs(i0)]
for k, r in enumerate(runs(i0), 1):
    p(f"run {k}: {day(r.index[0])} {r.index[0].year} to {day(r.index[-1])} {r.index[-1].year}",
      " / ".join(f"{table2[m][k - 1]:+.2f}" for m in ["average guess", "fully grown tree"]))
p(f"{day(d0)}: feature / label", f"{x0:+.2f} / {y0:+.2f}")
for k in range(1, K + 1):
    r = runs(i0)[k - 1]
    tree = fit("fully grown tree", r)
    leaf = tree.apply(pd.DataFrame({"feature": [x0]}))[0]
    in_leaf = r[tree.apply(r[["feature"]]) == leaf]     # the training rows of the leaf that answers
    p(f"run {k}, fully grown tree: rows in the leaf that answers / their days, features, labels",
      f"{len(in_leaf)} / " + ", ".join(f"{day(d)} {in_leaf.feature[d]:+.2f} {in_leaf.label[d]:+.2f}" for d in in_leaf.index))

# --------------------------------- the decomposition on one day, by hand ----
print(f"\n== {day(d0)}: average squared miss = squared miss of the average + variance ==")
for m in ["average guess", "fully grown tree"]:
    preds = np.round(table2[m], 2)                       # the two decimals Table 2 shows
    avg = preds.mean()
    sq = (y0 - preds) ** 2
    var = ((preds - avg) ** 2).mean()                    # average squared distance from the average
    p(f"{m}: sum of the five predictions / average", f"{preds.sum():+.2f} / {avg:+.3f}")
    p(f"{m}: five squared misses", " ".join(f"{s:.4f}" for s in sq))
    p(f"{m}: average squared miss", f"{sq.sum():.4f} / 5 = {sq.mean():.2f}")
    p(f"{m}: squared miss of the average prediction", f"({y0:+.2f} - {avg:+.3f})^2 = {(y0 - avg) ** 2:.2f}")
    p(f"{m}: five squared distances from the average", " ".join(f"{s:.4f}" for s in (preds - avg) ** 2))
    # Exact to six decimals (two-decimal predictions, three-decimal average); four-decimal terms do not add up.
    p(f"{m}: the same to six decimals / their sum", " ".join(f"{s:.6f}" for s in (preds - avg) ** 2) + f" / {((preds - avg) ** 2).sum():.6f}")
    p(f"{m}: variance", f"{((preds - avg) ** 2).sum():.4f} / 5 = {var:.2f}")
    p(f"{m}: squared miss of the average + variance", f"{(y0 - avg) ** 2:.2f} + {var:.2f} = {(y0 - avg) ** 2 + var:.2f}")
    assert abs(sq.mean() - ((y0 - avg) ** 2 + var)) < 1e-9
    assert round(round((y0 - avg) ** 2, 2) + round(var, 2), 2) == round(sq.mean(), 2)
    exact = np.array(table2[m])
    p(f"{m}: the same, from unrounded predictions", f"{np.mean((y0 - exact) ** 2):.2f} = {(y0 - exact.mean()) ** 2:.2f} + {exact.var():.2f}")

# ------------------------------------------------------------ the year ----
print("\n== the year: every day with five runs of ten rows before it ==")
days = range(K * N, len(rows))
p("days / first / last", f"{len(days)} / {rows.index[days[0]]:%d %B %Y} / {rows.index[days[-1]]:%d %B %Y}")
p("first training row of the first day's run 5", f"{rows.index[0]:%d %B %Y}")
year = {}
for m in METHODS:
    train, test, var, rest = [], [], [], []
    for i in days:
        x, y = rows.feature.iloc[i], rows.label.iloc[i]
        models = [fit(m, r) for r in runs(i)]
        preds = np.array([predict(mod, x) for mod in models])
        train.append(np.mean([np.mean((mod.predict(r[["feature"]]) - r.label) ** 2) for mod, r in zip(models, runs(i))]))
        test.append(np.mean((y - preds) ** 2))
        var.append(preds.var())                          # spread of the five predictions for this day
        rest.append((y - preds.mean()) ** 2)             # squared miss of their average
    year[m] = dict(train=np.mean(train), test=np.mean(test), var=np.mean(var), rest=np.mean(rest))
    assert abs(year[m]["test"] - year[m]["var"] - year[m]["rest"]) < 1e-9
    v = year[m]
    shown_rest = round(v["test"], 2) - round(v["var"], 2)    # the table's rest: test minus variance, as shown
    p(f"{m}: training / test / variance / rest = test - variance", f"{v['train']:.2f} / {v['test']:.2f} / {v['var']:.2f} / {shown_rest:.2f}")
    p(f"{m}: rest before rounding", f"{v['rest']:.3f}")
a, f = year["average guess"], year["fully grown tree"]
p("fully grown tree: test minus training", f"{f['test']:.2f} - {f['train']:.2f} = {f['test'] - f['train']:.2f}")
r2 = {m: {k: round(v, 2) for k, v in year[m].items()} for m in year}
p("fully grown tree minus average guess, from the shown values: test / variance / rest",
  f"{r2['fully grown tree']['test'] - r2['average guess']['test']:.2f} / {r2['fully grown tree']['var'] - r2['average guess']['var']:.2f} / "
  f"{(r2['fully grown tree']['test'] - r2['fully grown tree']['var']) - (r2['average guess']['test'] - r2['average guess']['var']):.2f}")
# If the five runs are independent: E[variance / 5] = 4/5 Var, E[rest] = bias^2 + noise + Var/5, so rest - variance/4 removes Var/5.
for m in ["average guess", "fully grown tree"]:
    p(f"{m}: rest minus a quarter of the variance (independent runs)", f"{year[m]['rest'] - year[m]['var'] / 4:.2f}")
assert round(a["rest"] - a["var"] / 4, 2) == 4.02 and round(f["rest"] - f["var"] / 4, 2) == 4.09

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 3.8))
for yrow, (m, colour) in enumerate([("fully grown tree", cs.MAROON), ("average guess", cs.BLUE)]):
    preds = np.round(table2[m], 2)
    ax.scatter(preds, [yrow] * K, color=colour, s=50, zorder=3, label=f"{m}: one training set")
    ax.scatter([preds.mean()], [yrow], marker="|", s=500, color=colour, zorder=4, label=f"_{m} average")
    cs.note(ax, minus(f"average {preds.mean():+.2f}"), (preds.mean(), yrow), (6, 14), dot=False)
one_day = np.round(table2["fully grown tree"], 2)[4]
cs.note(ax, f"run 5: a leaf made from {day(in_leaf.index[0])} alone", (one_day, 0), (-90, -30), dot=False)
ax.axvline(y0, color=cs.GREY, lw=1.5, ls="--", label=minus(f"the label: {day(last)} closed {y0:+.2f}%"))
ax.set_yticks([0, 1], ["Fully grown\ntree", "Average\nguess"])
ax.set_ylim(-0.7, 1.7)
ax.set_xlim(-3, 7.5)
ax.set_xlabel(f"Prediction for {day(last)}'s return (%)")
cs.title(ax, f"Five training sets, five predictions for {day(last)}")
ax.legend()
cs.save(fig, OUT / "five-predictions.svg")

fig, ax = plt.subplots(figsize=(8, 5))
xs = np.arange(len(METHODS))
for key, colour, name in [("test", cs.MAROON, "average squared miss on the day after (test)"),
                          ("train", cs.BLUE, "average squared miss on the training rows"),
                          ("var", cs.AMBER, "variance: spread of the five predictions")]:
    ax.plot(xs, [year[m][key] for m in METHODS], color=colour, lw=2, marker="o", label=name)
cs.note(ax, f"{f['train']:.2f}", (xs[-1], f["train"]), (-30, 12))
cs.note(ax, f"{f['test']:.2f}", (xs[-1], f["test"]), (-30, -16))
ax.set_xticks(xs, ["Average\nguess", "Depth 1", "Depth 2", "Depth 3", "Fully\ngrown"])
ax.set_ylim(0, max(year[m]["test"] for m in METHODS) * 1.15)
ax.set_xlabel("Method, from the least flexible to the most")
ax.set_ylabel("Squared miss or variance (% squared)")
cs.title(ax, f"Training error, test error and variance on {len(days)} days")
ax.legend()
cs.save(fig, OUT / "by-flexibility.svg")
