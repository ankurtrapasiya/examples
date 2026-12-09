# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and the chart for the post "Choosing a model is a systems decision".

One company: Netflix (NFLX). Each row is one trading day: its feature is that day's return and
its label is the next trading day's return, both in percent to two decimals. Five scikit-learn
models with their defaults (a line, one tree, k-nearest neighbours, a random forest, gradient
boosting) and the average guess are compared on more than the test error: what each keeps after
training, and what each predicts for a return outside its training rows.
Prices: one year of closes, adjusted for share splits and dividends, to 14 October 2026, the
last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/choosing-a-model/choose.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("choosing-a-model")


def p(label, value):
    print(f"{label:<74} {value}")


def models():
    """The library's defaults; a fixed random_state where the model draws at random."""
    return {
        "average guess": DummyRegressor(),
        "line": LinearRegression(),
        "tree": DecisionTreeRegressor(random_state=0),
        "neighbours": KNeighborsRegressor(),
        "forest": RandomForestRegressor(random_state=0),
        "boosting": GradientBoostingRegressor(random_state=0),
    }


def leaves(m):
    """Leaves kept by a fitted tree model (all trees of an ensemble)."""
    if isinstance(m, DecisionTreeRegressor):
        return m.get_n_leaves()
    return sum(t.get_n_leaves() for t in np.ravel(m.estimators_))


def mse(y, pred):
    return float(np.mean((np.asarray(y) - np.asarray(pred)) ** 2))


day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")

# Prices to the cent, as the post's table shows them; returns in percent to two decimals.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NFLX"]
rows = pd.DataFrame({"close": px})
rows["ret"] = ((px / px.shift(1) - 1) * 100).round(2)     # feature: the day's return
rows["label"] = rows.ret.shift(-1)                        # label: the next day's return
new = rows.iloc[[-1]]                                     # the last day: a feature, no label yet
year = rows.iloc[1:-1]                                    # every day with a feature and a label
ten = year.tail(10)
X, y = ten[["ret"]], ten.label

print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}")
print("== Table 1: close in dollars, return and next day's return in percent ==")
first = rows.index[-12]
p(f"{day(first)}: close (the day before the ten)", f"{px[first]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / next day", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {ten.label[d]:+.2f}")
d_new = new.index[0]
p(f"{day(d_new)}: close / return / next day", f"{new.close[d_new]:.2f} / {new.ret[d_new]:+.2f} / not known")
p(f"{day(d_new)}: return redone from the closes", f"{(new.close[d_new] / px[ten.index[-1]] - 1) * 100:+.2f}")
p("ten rows: lowest / highest return (the training range)", f"{X.ret.min():+.2f} / {X.ret.max():+.2f}")
p("ten rows: sum of labels / average label", f"{y.sum():.2f} / {y.mean():.3f}")

# ------------------------------------------------------------- the year ----
print("\n== the year: date split ==")
train = year[year.index <= "2026-06-30"]
test = year[year.index > "2026-06-30"]
p("rows with a feature and a label / first / last", f"{len(year)} / {year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y}")
p("training rows / last day", f"{len(train)} / {train.index[-1]:%d %B %Y}")
p("test rows / first day", f"{len(test)} / {test.index[0]:%d %B %Y}")
lo, hi = train.ret.min(), train.ret.max()
p("training range of the feature: lowest / highest", f"{lo:+.2f} ({day(train.ret.idxmin())} {train.ret.idxmin().year}) / {hi:+.2f} ({day(train.ret.idxmax())} {train.ret.idxmax().year})")
outside = ((test.ret < lo) | (test.ret > hi)).sum()
p("test rows with a feature outside the training range", outside)
p("test rows: lowest / highest feature", f"{test.ret.min():+.2f} / {test.ret.max():+.2f}")

fitted_year = {}
print("model: training MSE / test MSE / what it keeps")
for name, m in models().items():
    m.fit(train[["ret"]], train.label)
    fitted_year[name] = m
    tr, te = mse(train.label, m.predict(train[["ret"]])), mse(test.label, m.predict(test[["ret"]]))
    if name == "average guess":
        keeps = f"{m.constant_.size} number"
    elif name == "line":
        keeps = f"{m.coef_.size + 1} numbers"  # the weights and the intercept
    elif name == "neighbours":
        keeps = f"{m.n_samples_fit_} rows"
    elif name == "tree":
        keeps = f"1 tree, {leaves(m)} leaves"
    else:
        keeps = f"{np.size(m.estimators_)} trees, {leaves(m):,} leaves"
    p(f"  {name}", f"{tr:.3f} / {te:.3f} / {keeps}")
te_line = mse(test.label, fitted_year["line"].predict(test[["ret"]]))
te_avg = mse(test.label, fitted_year["average guess"].predict(test[["ret"]]))
p("test MSE: average guess / line / gap", f"{te_avg:.4f} / {te_line:.4f} / {te_avg - te_line:.3f}")
line_y = fitted_year["line"]
p("year line: intercept / weight", f"{line_y.intercept_:+.3f} / {line_y.coef_[0]:+.3f}")
p("year tree: depth", fitted_year["tree"].get_depth())
gb_y = fitted_year["boosting"]
p("year boosting: leaves per tree, most", max(t.get_n_leaves() for t in np.ravel(gb_y.estimators_)))

# ------------------------------------------------------- the ten rows ----
print("\n== five models trained on the ten rows ==")
fit10 = {name: m.fit(X, y) for name, m in models().items()}
line10 = fit10["line"]
a, w = line10.intercept_, line10.coef_[0]
p("line: intercept / weight", f"{a:+.4f} / {w:+.4f}")
p("tree: leaves / depth", f"{fit10['tree'].get_n_leaves()} / {fit10['tree'].get_depth()}")
p("forest: trees / leaves in all", f"{np.size(fit10['forest'].estimators_)} / {leaves(fit10['forest'])}")
p("boosting: trees / leaves in all", f"{np.size(fit10['boosting'].estimators_)} / {leaves(fit10['boosting'])}")
p("neighbours: rows kept", fit10["neighbours"].n_samples_fit_)

# The day outside the range: the year's second-largest fall, 17 April 2026.
far = year.ret.nsmallest(2).index[1]
x_far = year.ret[far]
p("the day outside: date / return / next day's return", f"{far:%d %B %Y} / {x_far:+.2f} / {year.label[far]:+.2f}")
p("its close and the close before", f"{rows.close[far]:.2f} / {rows.close.shift(1)[far]:.2f}")
edge = X.ret.min()
q = pd.DataFrame({"ret": [x_far, edge]})
print("model: prediction for the day outside / for the lowest training return")
pred_far = {}
for name, m in fit10.items():
    pf, pe = m.predict(q)
    pred_far[name] = pf
    p(f"  {name}", f"{pf:+.2f} / {pe:+.2f}")
    if name not in ("line",):
        assert abs(pf - pe) < 1e-12        # past the lowest training row, these stop changing
p("line: weight x return", f"{w:.4f} x ({x_far:+.2f}) = {round(w, 4) * x_far:+.6f}")
p("line by hand: intercept + weight x return", f"{a:+.4f} + {w:+.4f} x ({x_far:+.2f}) = {a + w * x_far:+.2f}")
assert abs(round(a, 4) + round(w, 4) * x_far - pred_far["line"]) < 0.005
low_day = X.ret.idxmin()
p(f"tree: the lowest training row ({day(low_day)}), its label", f"{X.ret[low_day]:+.2f} -> {y[low_day]:+.2f}")
five = X.ret.nsmallest(5).index
p("neighbours: the five lowest returns", " ".join(f"{day(d)} {X.ret[d]:+.2f}" for d in five))
p("neighbours: their labels, sum / average", " ".join(f"{y[d]:+.2f}" for d in five) + f" -> {y[five].sum():+.2f} / {y[five].mean():+.3f}")
assert abs(y[five].mean() - pred_far["neighbours"]) < 1e-12
p("ten labels: lowest / highest", f"{y.min():+.2f} / {y.max():+.2f}")
for name in ("tree", "neighbours", "forest", "boosting"):
    assert y.min() - 1e-12 <= pred_far[name] <= y.max() + 1e-12

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5))
grid = pd.DataFrame({"ret": np.linspace(-11, 3.5, 1451)})
ax.axvspan(edge, X.ret.max(), color=cs.GREY, alpha=0.15, lw=0)
ax.scatter(X.ret, y, color=cs.GREY, s=40, zorder=3, label="one training row: return, next day")
ax.plot(grid.ret, fit10["line"].predict(grid), color=cs.MAROON, lw=2, label="line")
ax.plot(grid.ret, fit10["tree"].predict(grid), color=cs.BLUE, lw=1.8, label="tree")
ax.plot(grid.ret, fit10["neighbours"].predict(grid), color=cs.GREEN, lw=1.8, ls="--", label="k-nearest neighbours, k = 5")
ax.axvline(x_far, color=cs.GREY, lw=1, ls=":")
cs.note(ax, minus(f"line: {pred_far['line']:+.2f}"), (x_far, pred_far["line"]), (14, -10))
cs.note(ax, minus(f"tree: {pred_far['tree']:+.2f}"), (x_far, pred_far["tree"]), (14, 5))
cs.note(ax, minus(f"neighbours: {pred_far['neighbours']:+.2f}"), (x_far, pred_far["neighbours"]), (14, 12))
cs.note(ax, "training range", (X.ret.mean(), y.max() + 0.6), (-30, 4), dot=False)
lo_y = min(pred_far["line"], y.min()) - 1.2
ax.set_ylim(lo_y, max(y.max(), pred_far["line"]) + 1.4)
ax.set_xlim(-11, 3.5)
ax.set_xlabel("Netflix's return that day (%)")
ax.set_ylabel("Next day's return, predicted or real (%)")
cs.title(ax, f"Ten rows of Netflix and the answer for {far.day} April's {minus(f'{x_far:.2f}')}%")
ax.legend()
cs.save(fig, OUT / "outside-the-range.svg")
p("chart: y-axis from / to", f"{lo_y:.2f} / {max(y.max(), pred_far['line']) + 1.4:.2f}")
