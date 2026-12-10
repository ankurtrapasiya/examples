# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and charts for the post "Boosting: models that learn from the last one's mistakes".

One company: Costco (COST). Each row is one trading day: its feature is that day's return and
its label is the next trading day's return, both in percent to two decimals. The model is
scikit-learn's GradientBoostingRegressor with squared error and trees of depth 1 (stumps). The
first round is redone by hand with plain pandas (the average guess, the misses, the two leaf
values, the new predictions) and checked against the library's staged predictions.
Prices: one year of closes, adjusted for dividends, to 13 October 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/boosting/boosting.py
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("boosting")
RATE = 0.1            # the library's default learning rate
ROUNDS = 300          # rounds for the year: three times the library's default of 100


def p(label, value):
    print(f"{label:<74} {value}")


def booster(rounds, rate=RATE):
    """Squared error, stumps, the library's defaults otherwise (start: the average label)."""
    return GradientBoostingRegressor(loss="squared_error", learning_rate=rate, n_estimators=rounds,
                                     max_depth=1, random_state=0)


def mse(y, pred):
    return float(np.mean((np.asarray(y) - np.asarray(pred)) ** 2))


day = lambda d: f"{d.day} {d:%b}"

# Prices to the cent, as the post's table shows them; returns in percent to two decimals.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["COST"]
rows = pd.DataFrame({"close": px})
rows["ret"] = ((px / px.shift(1) - 1) * 100).round(2)     # feature: the day's return
rows["label"] = rows.ret.shift(-1)                        # label: the next day's return
new = rows.iloc[[-1]]                                     # the last day: a feature, no label yet
year = rows.iloc[1:-1]                                    # every day with a feature and a label
ten = year.tail(10)
X, y = ten[["ret"]], ten.label

print(f"scikit-learn {sklearn.__version__}")
print("== Table 1: close in dollars, return and next day's return in percent ==")
first = rows.index[-12]
p(f"{day(first)}: close (the day before the ten)", f"{px[first]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / next day", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {ten.label[d]:+.2f}")
d_new = new.index[0]
p(f"{day(d_new)}: close / return / next day", f"{new.close[d_new]:.2f} / {new.ret[d_new]:+.2f} / not known")

# ------------------------------------------------------------ round 0 by hand ----
print("\n== round 0: the average guess ==")
start = y.mean()
p("sum of the ten labels / average label", f"{y.sum():.2f} / {start:.3f}")
miss0 = y - start
for d in ten.index:
    p(f"{day(d)}: label / miss of the average guess", f"{y[d]:+.2f} / {miss0[d]:+.3f}")
p("mean squared error of the average guess on the ten rows", f"{mse(y, [start] * 10):.3f}")

# ------------------------------------------------------- round 1: the library ----
one = booster(1).fit(X, y)
stump = one.estimators_[0, 0]
t = stump.tree_.threshold[0]
assert abs(one.init_.constant_.ravel()[0] - start) < 1e-12      # the library starts from the average label
left, right = ten.ret <= t, ten.ret > t
below, above = ten.ret[left].max(), ten.ret[right].min()
leaf_left, leaf_right = miss0[left].mean(), miss0[right].mean()
lib_left, lib_right = stump.tree_.value[1, 0, 0], stump.tree_.value[2, 0, 0]
assert abs(lib_left - leaf_left) < 1e-12 and abs(lib_right - leaf_right) < 1e-12   # leaf value = mean miss
assert abs(t - (below + above) / 2) < 1e-6

print("\n== round 1: the stump the library fits to the misses ==")
p("threshold / the two returns next to it", f"{t:.3f} / {below:+.2f} and {above:+.2f}")
p("rows at or below / above", f"{left.sum()} ({', '.join(day(d) for d in ten.index[left])}) / {right.sum()}")
p("sum of the misses at or below / above", f"{miss0[left].sum():+.3f} / {miss0[right].sum():+.3f}")
p("leaf value at or below (mean miss) / above", f"{leaf_left:+.4f} / {leaf_right:+.4f}")
p("leaf value x learning rate: at or below / above", f"{RATE * leaf_left:+.4f} / {RATE * leaf_right:+.4f}")
p("prediction after round 1: at or below / above", f"{start + RATE * leaf_left:+.4f} / {start + RATE * leaf_right:+.4f}")
pred1 = start + RATE * np.where(left, leaf_left, leaf_right)
lib1 = next(one.staged_predict(X))
assert np.allclose(pred1, lib1)
miss1 = y - pred1
for d, a, b in zip(ten.index, pred1, miss1):
    p(f"{day(d)}: prediction after round 1 / miss", f"{a:+.3f} / {b:+.3f}")
p("mean squared error on the ten rows: round 0 / round 1", f"{mse(y, [start] * 10):.3f} / {mse(y, pred1):.3f}")
# the same stump at rate 1.0 moves each prediction to the mean label of its side
full = booster(1, rate=1.0).fit(X, y)
p("rate 1.0, one round: prediction at or below / above", f"{full.predict(X)[left.values][0]:+.3f} / {full.predict(X)[right.values][0]:+.3f}")
p("mean label at or below / above", f"{y[left].mean():+.3f} / {y[right].mean():+.3f}")
assert np.allclose(full.predict(X), np.where(left, y[left].mean(), y[right].mean()))
p("rate 1.0, one round: mean squared error on the ten rows", f"{mse(y, full.predict(X)):.3f}")

# --------------------------------------------- more rounds on the ten rows ----
print("\n== more rounds on the ten rows (rate 0.1, stumps) ==")
many = booster(ROUNDS).fit(X, y)
staged = list(many.staged_predict(X))
for k in [1, 2, 10, 100, 300]:
    p(f"after {k} rounds: mean squared error on the ten rows", f"{mse(y, staged[k - 1]):.3f}")
p(f"after 2 rounds: the second stump's threshold", f"{many.estimators_[1, 0].tree_.threshold[0]:.3f}")
on_new = list(many.staged_predict(new[["ret"]]))
p(f"{day(d_new)} ({new.ret[d_new]:+.2f}%): prediction after 1 / 10 / 100 / 300 rounds",
  " / ".join(f"{on_new[k - 1][0]:+.3f}" for k in [1, 10, 100, 300]))
d0 = ten.index[0]                                         # 29 September, the row with the largest miss
p(f"{day(d0)} (return {ten.ret[d0]:+.2f}, label {y[d0]:+.2f}): prediction after 1 / 100 rounds",
  f"{staged[0][0]:+.3f} / {staged[99][0]:+.3f}")
default = booster(100).fit(X, y)                          # 100 rounds: the library's default count
assert abs(default.predict(new[["ret"]])[0] - on_new[99][0]) < 1e-12
p(f"{day(d_new)}: 100 rounds added to the average guess", f"{on_new[99][0] - start:+.3f}")

# ------------------------------------------------------- the year, by date ----
print("\n== the year: train on the earlier rows, test on the later rows ==")
train, test = year[:"2026-06-30"], year["2026-07-01":]
assert len(train) + len(test) == len(year) and train.index[-1] < test.index[0]
p("rows in the year / first / last", f"{len(year)} / {year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y}")
p("training rows / first / last", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows / first / last", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
yr = booster(ROUNDS).fit(train[["ret"]], train.label)
avg = train.label.mean()
tr_err = [mse(train.label, s) for s in yr.staged_predict(train[["ret"]])]
te_err = [mse(test.label, s) for s in yr.staged_predict(test[["ret"]])]
tr0, te0 = mse(train.label, [avg] * len(train)), mse(test.label, [avg] * len(test))
p("average guess (round 0): training label average", f"{avg:+.3f}")
p("round 0, the average guess: training / test mean squared error", f"{tr0:.3f} / {te0:.3f}")
for k in [1, 10, 50, 100, 200, 300]:
    p(f"after {k} rounds: training / test mean squared error", f"{tr_err[k - 1]:.3f} / {te_err[k - 1]:.3f}")
all_te = [te0] + te_err                                  # index = number of rounds, 0 = the average guess
best = int(np.argmin(all_te))
p("number of rounds with the lowest test error / its test error", f"{best} / {all_te[best]:.3f}")
p("test error above the average guess's after every round from 1", str(all(e > te0 for e in te_err)))
assert all(a >= b - 1e-12 for a, b in zip([tr0] + tr_err, tr_err))   # training error never rises
p("training error never rises from one round to the next", "True")

# -------------------------------------------------------------------- charts ----
cs.apply()
# Figure 1: the ten rows, the average guess, the line after 1 round and, one step of the slider
# each, the line after more rounds (cs.layers). Without script the chart shows 100 rounds.
STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 300]


def into_layer(path, gid, k):
    """Wrap the group `gid` (a note, which keeps its own id for its style) in the group layer-k."""
    svg = path.read_text()
    i = svg.index(f'<g id="{gid}">')
    depth, j = 0, i
    while True:
        tag = re.compile(r"<g[ >]|</g>").search(svg, j)
        depth += -1 if tag.group() == "</g>" else 1
        j = tag.end()
        if depth == 0:
            break
    path.write_text(svg[:i] + f'<g id="layer-{k}">' + svg[i:j] + "</g>" + svg[j:])


fig, ax = plt.subplots(figsize=(8, 4.2))
grid = pd.DataFrame({"ret": np.linspace(ten.ret.min() - 0.3, ten.ret.max() + 0.3, 600)})
stages = list(many.staged_predict(grid))
ax.axhline(start, color=cs.GREY, lw=1.2, ls="--", label="round 0: the average guess")
ax.plot(grid.ret, stages[0], color=cs.PURPLE, lw=1.4, label="after 1 round")
ax.plot([], [], color=cs.MAROON, lw=1.8, label="after the number of rounds on the slider")
ax.scatter(ten.ret, ten.label, s=40, color=cs.AMBER, zorder=4,
           label="a training row: the next day's return")
for s, k in enumerate(STEPS):
    rounds = f"{k} round{'s' if k > 1 else ''}"
    ax.plot(grid.ret, stages[k - 1], color=cs.MAROON, lw=1.8, label="_", gid=f"layer-{s}")
    # a note's text keeps its own id (for its style) and is wrapped into the layer after saving;
    # its arrow and its dot are drawn apart from the text, so they take the layer's id here
    for name, xy, off, text in [("new", (new.ret[d_new], on_new[k - 1][0]), (-20, 30), f"{day(d_new)}, {new.ret[d_new]:+.2f}%: {on_new[k - 1][0]:+.3f} after {rounds}"),
                                ("d0", (ten.ret[d0], staged[k - 1][0]), (25, -22), f"{day(d0)}: {staged[k - 1][0]:+.3f} after {rounds}")]:
        ax.plot(*([v] for v in xy), "o", ms=4.5, color=cs.INK, label="_", zorder=5, gid=f"layer-{s}")
        a = cs.note(ax, text.replace("-", "−"), xy, off, dot=False)
        a.set_gid(f"chart-note-{name}{s}")
        a.arrow_patch.set_gid(f"layer-{s}")
    p(f"Figure 1, after {rounds}: {day(d_new)} / {day(d0)}", f"{on_new[k - 1][0]:+.3f} / {staged[k - 1][0]:+.3f}")
ax.set_ylim(top=1.8)                                      # room for the note of 13 October at 300 rounds
ax.set_xlabel("Costco's return that day (%)")
ax.set_ylabel("Next day's return (%)")
cs.title(ax, "Ten rows of Costco: the prediction round by round")
ax.legend()
path = OUT / "rounds-ten-rows.svg"
cs.save(fig, path)
for s in range(len(STEPS)):
    into_layer(path, f"chart-note-new{s}", s)
    into_layer(path, f"chart-note-d0{s}", s)
cs.layers(path, "Rounds:", STEPS, start=STEPS.index(100))

# Figure 2: training and test error by number of rounds, on the year
fig, ax = plt.subplots(figsize=(8, 4.2))
k = np.arange(0, ROUNDS + 1)
ax.plot(k, [tr0] + tr_err, color=cs.BLUE, label=f"training rows ({len(train)} days to 30 June)")
ax.plot(k, [te0] + te_err, color=cs.MAROON, label=f"test rows ({len(test)} days from 1 July)")
cs.note(ax, f"round 0, the average guess: {te0:.3f}", (0, te0), (30, 18))
cs.note(ax, f"after {ROUNDS} rounds: {te_err[-1]:.3f}", (ROUNDS, te_err[-1]), (-20, -40))
ax.set_xlabel("Number of rounds (stumps added)")
ax.set_ylabel("Mean squared error (% squared)")
cs.title(ax, "Costco, one year: training and test error by number of rounds")
ax.legend()
cs.save(fig, OUT / "error-by-rounds.svg")
