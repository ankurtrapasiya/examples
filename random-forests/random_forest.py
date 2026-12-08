# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers for the post "Random forests: bagging with one extra rule".

One company: Morgan Stanley (MS). Each row is one trading day. Its features are
the day's return, the 5-day return and the 20-day return, in percent; its label is the next
trading day's return, in percent. Bagged trees are scikit-learn's BaggingRegressor (default estimator: a fully grown
DecisionTreeRegressor); random forests are RandomForestRegressor with max_features set.
Prices: one year of closes, adjusted for dividends, to 9 October 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/random-forests/random_forest.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor

FEATURES = ["ret", "ret5", "ret20"]
NAMES = {"ret": "return", "ret5": "5-day", "ret20": "20-day"}


def p(label, value):
    print(f"{label:<66} {value}")


def trees(model, X):
    """Each tree's first-split feature and its predictions for the rows of X."""
    feats = getattr(model, "estimators_features_", [np.arange(len(FEATURES))] * len(model.estimators_))
    first = [FEATURES[f[t.tree_.feature[0]]] for t, f in zip(model.estimators_, feats)]
    preds = np.array([t.predict(X[:, f]) for t, f in zip(model.estimators_, feats)])
    return first, preds


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2).MS
rows = pd.DataFrame({
    "close": px,
    "ret": ((px / px.shift(1) - 1) * 100).round(2),     # the day's return, percent
    "ret5": ((px / px.shift(5) - 1) * 100).round(2),    # the return over the last five days, percent
    "ret20": ((px / px.shift(20) - 1) * 100).round(2),  # the return over the last twenty days, percent
})
rows["next"] = rows.ret.shift(-1)                       # label: the next trading day's return, percent
rows = rows.dropna()
day = lambda d: f"{d.day} {d:%b}"
p("scikit-learn version", sklearn.__version__)

# ------------------------------------------------------------ the ten rows ----
print("\n== ten training rows and the day to predict ==")
ten, query = rows.iloc[-11:-1], rows.iloc[[-1]]
for d, r in rows.iloc[-11:].iterrows():
    p(f"{day(d)}: close / return / 5-day / 20-day / next return", f"{r.close:.2f} / {r.ret:+.2f} / {r.ret5:+.2f} / {r.ret20:+.2f} / {r.next:+.2f}")
q = query.index[0]
i = px.index.get_loc(q)
for k in [1, 5, 20]:
    p(f"{day(q)}: close / close {k} days before ({day(px.index[i - k])}) / return", f"{px[q]:.2f} / {px.iloc[i - k]:.2f} / {(px[q] / px.iloc[i - k] - 1) * 100:+.2f}")
p(f"{day(q)}: next close ({day(px.index[i + 1])}) / next return", f"{px.iloc[i + 1]:.2f} / {(px.iloc[i + 1] / px[q] - 1) * 100:+.2f}")
p("first close the snippet needs (20 days before the first row)", f"{day(px.index[px.index.get_loc(ten.index[0]) - 20])}")

p("p = 3 features: square root of p / share of questions without a given feature when m = 1",
  f"{np.sqrt(3):.2f} / {(3 - 1) / 3:.2f}")
Xt, yt, Xq = ten[FEATURES].to_numpy(), ten.next.to_numpy(), query[FEATURES].to_numpy()
small = {
    "bagging": BaggingRegressor(n_estimators=10, random_state=0).fit(Xt, yt),
    "forest": RandomForestRegressor(n_estimators=10, max_features=1, random_state=0).fit(Xt, yt),
}
for name, model in small.items():
    first, preds = trees(model, Xq)
    preds = preds[:, 0].round(2)
    for i, (f, v) in enumerate(zip(first, preds), 1):
        p(f"{name}, tree {i}: first split / prediction for {day(q)}'s next return", f"{NAMES[f]} / {v:.2f}")
    p(f"{name}: first questions by feature", {NAMES[k]: v for k, v in pd.Series(first).value_counts().items()})
    p(f"{name}: sum of the ten predictions / average", f"{preds.sum():.2f} / {preds.mean():.3f}")
    p(f"{name}: the model's own prediction", f"{model.predict(Xq)[0]:.2f}")
    p(f"{name}: how many trees give each prediction", pd.Series(preds).value_counts().sort_index().to_dict())
    assert abs(preds.mean() - model.predict(Xq)[0]) < 0.006   # the model averages its trees
    p(f"{name}: label minus the average", f"{query.next.iloc[0] - round(preds.mean(), 2):+.2f}")
p(f"label: the return of the next day after {day(q)}", f"{query.next.iloc[0]:+.2f}")

# ---------------------------------------------------------------- the year ----
print("\n== the year: train before 1 July 2026, test from 1 July ==")
train, test = rows[rows.index < "2026-07-01"], rows[rows.index >= "2026-07-01"]
p("training rows: first / last / number", f"{day(train.index[0])} {train.index[0].year} / {day(train.index[-1])} / {len(train)}")
p("test rows: first / last / number", f"{day(test.index[0])} / {day(test.index[-1])} {test.index[-1].year} / {len(test)}")
X, y, Xs, ys = train[FEATURES].to_numpy(), train.next.to_numpy(), test[FEATURES].to_numpy(), test.next.to_numpy()
big = {
    "bagging (3 of 3)": BaggingRegressor(n_estimators=100, random_state=0).fit(X, y),
    "forest, 2 of 3": RandomForestRegressor(n_estimators=100, max_features=2, random_state=0).fit(X, y),
    "forest, 1 of 3": RandomForestRegressor(n_estimators=100, max_features=1, random_state=0).fit(X, y),
}
year = {}
for name, model in big.items():
    first, preds = trees(model, Xs)
    pairs = np.corrcoef(preds)[np.triu_indices(len(preds), 1)]   # every pair of trees, over the test days
    year[name] = preds
    p(f"{name}: first splits by feature", {NAMES[k]: v for k, v in pd.Series(first).value_counts().items()})
    p(f"{name}: average correlation of two trees' predictions", f"{pairs.mean():.2f}")
    p(f"{name}: one tree's MSE, averaged over the trees", f"{np.mean((ys - preds) ** 2):.2f}")
    p(f"{name}: the average's MSE", f"{np.mean((ys - preds.mean(0)) ** 2):.2f}")
    p(f"{name}: share of one tree's MSE that averaging removes", f"{1 - np.mean((ys - preds.mean(0)) ** 2) / np.mean((ys - preds) ** 2):.0%}")
    assert np.allclose(preds.mean(0), model.predict(Xs), atol=1e-3)
    # one tree's MSE = the average's MSE + the spread of the trees around their average
    spread = np.mean((preds - preds.mean(0)) ** 2)
    p(f"{name}: one tree's MSE - the average's MSE = spread of the trees", f"{spread:.2f}")
    assert abs(np.mean((ys - preds) ** 2) - np.mean((ys - preds.mean(0)) ** 2) - spread) < 1e-6
p("average guess (mean label of the training rows) / its MSE", f"{y.mean():+.3f} / {np.mean((ys - y.mean()) ** 2):.2f}")
default = RandomForestRegressor(random_state=0).fit(X, y)
p("RandomForestRegressor defaults: n_estimators / max_features", f"{default.n_estimators} / {default.max_features}")
first_default, preds_default = trees(default, Xs)
p("defaults: same test-day predictions as max_features=3", np.allclose(preds_default, trees(RandomForestRegressor(max_features=3, random_state=0).fit(X, y), Xs)[1]))

