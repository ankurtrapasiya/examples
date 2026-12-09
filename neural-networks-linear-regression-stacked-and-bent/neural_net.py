# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4", "pandas==3.0.6", "matplotlib==3.11.2", "scikit-learn==1.9.1"]
# ///
"""Numbers and charts for the post "Neural networks: linear regression, stacked and bent".

One company: Tesla (TSLA). Each row is one trading day: its feature is that day's return and its
label is the next trading day's return, both in percent to two decimals. The model is
scikit-learn's MLPRegressor with one hidden layer of two ReLU units, fitted by plain gradient
descent (solver "sgd" with no momentum; with fewer than 200 rows the library's batch is every
row). The hidden units, the output and the network without its ReLU are redone by hand with
plain numpy from the fitted weights; the second step of gradient descent for the output
intercept is redone by hand and checked against the library.
Prices: one year of closes, adjusted for dividends, to 25 November 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/neural-networks-linear-regression-stacked-and-bent/neural_net.py
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # max_iter=1 and 2 stop on purpose
OUT = cs.out_dir("neural-networks-linear-regression-stacked-and-bent")
RATE, START = 0.01, 2       # the post's learning rate and random start


def p(label, value):
    print(f"{label:<72} {value}")


def net(rate=RATE, start=START, steps=2000, activation="relu"):
    """Two hidden units; plain gradient descent: solver sgd, no momentum, no weight penalty, batch = every row."""
    return MLPRegressor(hidden_layer_sizes=(2,), activation=activation, solver="sgd", momentum=0,
                        alpha=0, learning_rate_init=rate, max_iter=steps, random_state=start)


def mse(label, pred):
    return float(((label - pred) ** 2).mean())


# Prices to the cent, as the post's table shows them; returns to two decimals.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["TSLA"]
ret = (px.pct_change() * 100).round(2)
rows = pd.DataFrame({"close": px, "ret": ret, "label": ret.shift(-1)})
labelled = rows.dropna()
ten = labelled.tail(10)                       # the post's training rows
last = rows.index[-1]                         # the day to predict: no label yet
X, y = ten[["ret"]], ten["label"]
x_new = rows.loc[[last], ["ret"]]
day = lambda d: f"{d.day} {d:%b}"
p("scikit-learn version", sklearn.__version__)

# ------------------------------------------------------------ the ten rows ----
print("== Table 1: closes in dollars, returns in percent ==")
before = rows.index[rows.index.get_loc(ten.index[0]) - 1]
p(f"{day(before)}: close", f"{px[before]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / label (next day's return)", f"{px[d]:.2f} / {ten.ret[d]:+.2f} / {ten.label[d]:+.2f}")
p(f"{day(last)}: close / return / label", f"{px[last]:.2f} / {rows.ret[last]:+.2f} / not known")
d0, d1 = rows.index[-2], last
p(f"{day(d1)}: return = close / close before - 1", f"{px[d1]:.2f} / {px[d0]:.2f} - 1 = {(px[d1] / px[d0] - 1) * 100:+.2f}%")

# --------------------------------------------------- the fitted network ----
print("\n== the network: two ReLU units, learning rate 0.01, start 2 ==")
m = net().fit(X, y)
w0, w1 = m.intercepts_[0], m.coefs_[0][0]        # each unit: intercept and weight
b0, b = m.intercepts_[1][0], m.coefs_[1][:, 0]   # output: intercept and one weight per unit
p("steps run (n_iter_)", m.n_iter_)
for k in range(2):
    p(f"unit {k + 1}: intercept / weight / bend at return = -intercept / weight",
      f"{w0[k]:+.3f} / {w1[k]:+.3f} / {-w0[k] / w1[k]:+.2f}")
p("output: intercept / weight of unit 1 / weight of unit 2", f"{b0:+.3f} / {b[0]:+.3f} / {b[1]:+.3f}")
z_rows = X.values @ m.coefs_[0] + w0
p("rows where unit 1 / unit 2 is on (sum above zero)", f"{(z_rows[:, 0] > 0).sum()} / {(z_rows[:, 1] > 0).sum()}")

# By hand, with the weights rounded to three decimals as the post shows them.
x = rows.ret[last]
W0, W1, B0, B = np.round(w0, 3), np.round(w1, 3), round(b0, 3), np.round(b, 3)
z = W0 + W1 * x
h = np.maximum(0, z)
p(f"{day(last)}: x", f"{x:+.2f}")
for k in range(2):
    p(f"{day(last)}: unit {k + 1} sum = intercept + weight x x / after ReLU",
      f"{W0[k]:+.3f} + {W1[k]:+.3f} x {x:+.2f} = {z[k]:+.3f} / {h[k]:.3f}")
yhat = B0 + B @ h
p(f"{day(last)}: output = intercept + w1 h1 + w2 h2",
  f"{B0:+.3f} + {B[0]:+.3f} x {h[0]:.3f} + {B[1]:+.3f} x {h[1]:.3f} = {yhat:+.3f}")
p(f"{day(last)}: the two products", f"{B[0] * h[0]:+.3f} / {B[1] * h[1]:+.3f}")
p(f"{day(last)}: library's prediction (unrounded weights)", f"{m.predict(x_new)[0]:+.3f}")
assert abs(yhat - m.predict(x_new)[0]) < 0.01

# ------------------------------------------------ no bend: one straight line ----
print("\n== the same weights with no ReLU: multiplied out ==")
c0 = B0 + B[0] * W0[0] + B[1] * W0[1]
c1 = B[0] * W1[0] + B[1] * W1[1]
p("intercept = b0 + b1 w10 + b2 w20", f"{B0:+.3f} + {B[0]:+.3f} x {W0[0]:+.3f} + {B[1]:+.3f} x {W0[1]:+.3f} = {c0:+.3f}")
p("  the two products", f"{B[0] * W0[0]:+.3f} / {B[1] * W0[1]:+.3f}")
p("slope = b1 w11 + b2 w21", f"{B[0]:+.3f} x {W1[0]:+.3f} + {B[1]:+.3f} x {W1[1]:+.3f} = {c1:+.3f}")
p("  the two products", f"{B[0] * W1[0]:+.3f} / {B[1] * W1[1]:+.3f}")
p(f"{day(last)}: no ReLU: slope x return / the line from the rounded numbers",
  f"{round(c1, 3) * x:+.3f} / {round(c0, 3) + round(round(c1, 3) * x, 3):+.3f}")
p(f"{day(last)}: no ReLU, layer by layer, unrounded weights", f"{B0 + B @ z:+.2f}")

# With ReLU: three straight pieces, split at the two bends (unit 1 is on left of +0.10,
# unit 2 left of -2.42, since both weights are negative).
print("\n== with ReLU: the straight pieces of the bent line ==")
assert W1[0] < 0 and W1[1] < 0 and -W0[1] / W1[1] < -W0[0] / W1[0]
pieces = [("below -2.42: both units on", c0, c1),
          ("-2.42 to +0.10: unit 1 on", B0 + B[0] * W0[0], B[0] * W1[0]),
          ("above +0.10: both off", B0, 0.0)]
for name, a, s_ in pieces:
    p(f"piece {name}: intercept / slope", f"{a:+.3f} / {s_:+.3f}")
for xv, (name, a, s_) in zip([-5.0, -1.0, 3.0], pieces):
    assert abs((B0 + B @ np.maximum(0, W0 + W1 * xv)) - (a + s_ * xv)) < 1e-9
grid = np.linspace(-10, 12, 23)
assert np.allclose(B0 + (W0 + np.outer(grid, W1)) @ B, c0 + c1 * grid)   # the same line at every x

# ------------------------------------------- ten rows: four models compared ----
print("\n== mean squared error on the ten training rows (percent squared) ==")
line = LinearRegression().fit(X, y)
lin_net = net(activation="identity").fit(X, y)
p("average guess (always the mean label)", f"{mse(y, y.mean()):.2f}  (mean label {y.mean():+.2f})")
p("least-squares line: intercept / slope / MSE", f"{line.intercept_:+.3f} / {line.coef_[0]:+.3f} / {mse(y, line.predict(X)):.2f}")
p("network with no activation (identity), same settings: MSE", f"{mse(y, lin_net.predict(X)):.2f}")
p("network with ReLU: MSE", f"{mse(y, m.predict(X)):.2f}")
p(f"{day(last)}: prediction, line / ReLU network", f"{line.predict(x_new)[0]:+.2f} / {m.predict(x_new)[0]:+.2f}")
assert mse(y, lin_net.predict(X)) >= mse(y, line.predict(X)) - 1e-9   # no line beats least squares
for d in ten.index:
    p(f"{day(d)}: label / network / line", f"{ten.label[d]:+.2f} / {m.predict(X.loc[[d]])[0]:+.2f} / {line.predict(X.loc[[d]])[0]:+.2f}")

# ------------------------------------------- one step of gradient descent ----
print("\n== the second step, by hand, for the output intercept ==")
s1 = net(steps=1).fit(X, y)
s2 = net(steps=2).fit(X, y)
miss1 = y - s1.predict(X)                     # label minus prediction after step 1
step = RATE * miss1.mean()
i1, i2 = s1.intercepts_[1][0], s2.intercepts_[1][0]
p("after step 1 / after step 2: output intercept", f"{i1:+.6f} / {i2:+.6f}")
p("change in step 2 / rate x average miss after step 1", f"{i2 - i1:+.6f} / {RATE} x {miss1.mean():+.5f} = {RATE * round(miss1.mean(), 5):+.6f}")
assert abs((i2 - i1) - step) < 1e-12
assert abs(s1.intercepts_[1][0] + step - s2.intercepts_[1][0]) < 1e-9
p("MSE before step 1 (twice the library's loss) / after the last step", f"{2 * m.loss_curve_[0]:.2f} / {mse(y, m.predict(X)):.2f}")

# ---------------------------------------------------- three learning rates ----
print("\n== learning rates: same start, at most 2000 steps ==")
curves = {}
for rate in [0.001, 0.01, 0.1]:
    r = net(rate=rate).fit(X, y)
    curves[rate] = 2 * np.array(r.loss_curve_)          # the library's loss is half the MSE
    p(f"rate {rate}: steps run / MSE at the start / MSE after the last step",
      f"{r.n_iter_} / {curves[rate][0]:.2f} / {mse(y, r.predict(X)):.2f}")
    rises = np.diff(curves[rate])
    p(f"rate {rate}: steps after which the error rose / largest rise", f"{(rises > 0).sum()} / {rises.max():.2f}")
c = curves[0.1]
jump = int(np.argmax(np.diff(c)))            # the step after which the error rose most
p("rate 0.1: MSE at step / at the next step (the largest rise)", f"{jump + 1}: {c[jump]:.2f} / {jump + 2}: {c[jump + 1]:.2f}")
low = int(np.argmin(c))                       # the library stops 10 steps after its last new low
p("rate 0.1: lowest MSE at step / value; any later step below it", f"{low + 1}: {c[low]:.2f}; {bool((c[low + 1:] < c[low]).any())}")

# -------------------------------------------------------- six random starts ----
print("\n== six random starts, learning rate 0.01 ==")
for s in range(6):
    r = net(start=s).fit(X, y)
    zz = X.values @ r.coefs_[0] + r.intercepts_[0]
    p(f"start {s}: steps / MSE on the ten rows / rows where unit 1, unit 2 is on",
      f"{r.n_iter_} / {mse(y, r.predict(X)):.2f} / {(zz[:, 0] > 0).sum()}, {(zz[:, 1] > 0).sum()}")

# ---------------------------------------------------------------- the year ----
print("\n== the year: date split, train to 31 July 2026, test from 1 August ==")
train = labelled[labelled.index < "2026-08-01"]
test = labelled[labelled.index >= "2026-08-01"]
p("rows with a label / training rows / test rows", f"{len(labelled)} / {len(train)} / {len(test)}")
p("training: first / last day; test: first / last day",
  f"{train.index[0]:%d %b %Y} / {train.index[-1]:%d %b %Y}; {test.index[0]:%d %b %Y} / {test.index[-1]:%d %b %Y}")
Xtr, Xte = train[["ret"]], test[["ret"]]
g = train.label.mean()
yl = LinearRegression().fit(Xtr, train.label)
p("average guess: training / test MSE", f"{mse(train.label, g):.2f} / {mse(test.label, g):.2f}")
p("least-squares line: training / test MSE", f"{mse(train.label, yl.predict(Xtr)):.2f} / {mse(test.label, yl.predict(Xte)):.2f}")
tr_mse, te_mse = [], []
for s in range(6):
    r = net(start=s).fit(Xtr, train.label)
    tr_mse.append(mse(train.label, r.predict(Xtr)))
    te_mse.append(mse(test.label, r.predict(Xte)))
    p(f"network, start {s}: steps / training / test MSE", f"{r.n_iter_} / {tr_mse[-1]:.2f} / {te_mse[-1]:.2f}")
p("network, six starts: training MSE lowest to highest", f"{min(tr_mse):.2f} to {max(tr_mse):.2f}")
p("network, six starts: test MSE lowest to highest", f"{min(te_mse):.2f} to {max(te_mse):.2f}")
p("starts with a test MSE below the average guess's", sum(t < mse(test.label, g) for t in te_mse))
assert max(tr_mse) < mse(train.label, yl.predict(Xtr))   # every start below the line on training rows

# ------------------------------------------------------------------ charts ----
cs.apply()
minus = lambda s: s.replace("-", "−")
fig, ax = plt.subplots(figsize=(8, 5))
xs = np.linspace(-8.5, 12.5, 421)
ax.scatter(ten.ret, ten.label, color=cs.GREY, s=40, zorder=3, label="one training day")
ax.plot(xs, m.predict(pd.DataFrame({"ret": xs})), color=cs.MAROON, lw=2, label="network, two ReLU units")
ax.plot(xs, line.predict(pd.DataFrame({"ret": xs})), color=cs.BLUE, lw=1.5, ls="--", label="least-squares line")
for k in range(2):
    xb = -w0[k] / w1[k]
    cs.note(ax, minus(f"unit {k + 1} bends at {xb:+.2f}"), (xb, m.predict(pd.DataFrame({"ret": [xb]}))[0]),
            (25, 40) if k == 0 else (-40, -45))
yp = m.predict(x_new)[0]
cs.note(ax, minus(f"{day(last)}: return {x:+.2f}, prediction {yp:+.2f}"), (x, yp), (30, -40))
d20 = ten.index[7]
cs.note(ax, minus(f"{day(d20)}: return {ten.ret[d20]:+.2f}, next day {ten.label[d20]:+.2f}"), (ten.ret[d20], ten.label[d20]), (25, 0), dot=False)
ax.set_xlim(-9.5, 13.5)
ax.set_ylim(-10, 15.5)
ax.set_xlabel("Tesla's return that day (%)")
ax.set_ylabel("Next day's return (%)")
cs.title(ax, "Ten days of Tesla: the network's bent line and the straight line")
ax.legend()
cs.save(fig, OUT / "bent-line.svg")

fig, ax = plt.subplots(figsize=(8, 5))
for rate, colour in [(0.001, cs.BLUE), (0.01, cs.MAROON), (0.1, cs.AMBER)]:
    c = curves[rate]
    ax.plot(np.arange(1, len(c) + 1), c, color=colour, lw=2, label=f"learning rate {rate}")
ax.set_xscale("log")
# label the values the text quotes: the jump at rate 0.1 and where each run ends (error after the last step)
cj = curves[0.1]
cs.note(ax, f"step {jump + 1}: {cj[jump]:.2f}", (jump + 1, cj[jump]), (-60, -30))
cs.note(ax, f"step {jump + 2}: {cj[jump + 1]:.2f}", (jump + 2, cj[jump + 1]), (25, 15))
ends = {}
for rate in [0.001, 0.01, 0.1]:
    r = net(rate=rate).fit(X, y)
    ends[rate] = (r.n_iter_, mse(y, r.predict(X)))
for rate, off in [(0.001, (-15, 75)), (0.01, (-5, 50)), (0.1, (60, 45))]:
    n, e = ends[rate]
    cs.note(ax, f"{e:.2f} after {n:,} steps", (n, curves[rate][-1]), off)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlabel("Step number (log scale)")
ax.set_ylabel("Mean squared error, ten rows (% squared)")
cs.title(ax, "Ten days of Tesla: training error at each step, three learning rates")
ax.legend()
cs.save(fig, OUT / "learning-rates.svg")
