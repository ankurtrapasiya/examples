# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and charts for the post "The data is part of the model".

One company: Nvidia (NVDA). One row per day: the feature is the day's return, the label is the
next day's return. The same straight line (scikit-learn's LinearRegression) is trained on
different rows, then scored on different test rows.
Prices: one year of adjusted closes to 2 September 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/data-is-part-of-the-model/sampling.py
"""
import re
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("data-is-part-of-the-model")


def p(label, value):
    print(f"{label:<74} {value}")


def train(d):
    """The straight line fitted to the rows of d: label = intercept + slope x feature."""
    return LinearRegression().fit(d[["feature"]], d["label"])


def learned(d, x):
    """Intercept, slope and the prediction for a feature of x."""
    m = train(d)
    return m.intercept_, m.coef_[0], m.intercept_ + m.coef_[0] * x


def scores(tr, te):
    """Average miss on the test rows: the line, and always guessing the training rows' average label."""
    guess = DummyRegressor(strategy="mean").fit(tr[["feature"]], tr["label"])
    return (mean_absolute_error(te["label"], train(tr).predict(te[["feature"]])),
            mean_absolute_error(te["label"], guess.predict(te[["feature"]])))


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
close = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NVDA"]
ret = ((close / close.shift(1) - 1) * 100).round(2)   # returns to two decimals, as the table shows them
rows = pd.DataFrame({"close": close, "feature": ret, "label": ret.shift(-1)}).dropna()   # one row per day
day = lambda d: f"{d.day} {d:%b}"
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# ------------------------------------------------------------ the ten rows ----
print("== ten rows: close in dollars, feature and label in percent ==")
ten = rows.tail(10)
last = close.index[-1]                     # the newest day: it has a feature and no label yet
x_new = ret[last]
p(f"{day(close.index[-12])}: close (the day before the ten rows)", f"{close.iloc[-12]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / feature (the day's return) / label (the next day's)", f"{ten.close[d]:.2f} / {ten.feature[d]:+.2f} / {ten.label[d]:+.2f}")
p(f"{day(last)}: close / feature / label", f"{close[last]:.2f} / {x_new:+.2f} / not known yet")
p(f"{day(last)}: close the day before / that day / return", f"{close.iloc[-2]:.2f} / {close[last]:.2f} / {(close[last] / close.iloc[-2] - 1) * 100:+.2f}%")
assert round((close[last] / close.iloc[-2] - 1) * 100, 2) == x_new
assert abs(ten.label.iloc[-1] - x_new) < 1e-12   # the last row's label is the newest day's return

a10, b10, pred10 = learned(ten, x_new)
p("line trained on the ten rows: intercept / slope", f"{a10:+.3f} / {b10:+.3f}")
p(f"its prediction for the day after {day(last)}: intercept + slope x feature", f"{a10:+.3f} + {b10:+.3f} x {x_new:+.2f} = {pred10:+.2f}")
assert round(round(a10, 3) + round(b10, 3) * x_new, 2) == round(pred10, 2)   # redoes from the digits shown
p("sum of the ten labels / their average", f"{ten.label.sum():+.2f} / {ten.label.mean():+.2f}")

miss10 = ten.label - train(ten).predict(ten[["feature"]])
for d in ten.index:
    p(f"{day(d)}: label - the ten-row line's prediction = miss", f"{ten.label[d]:+.2f} - {ten.label[d] - miss10[d]:+.2f} = {miss10[d]:+.2f}")
    assert round(ten.label[d] - round(ten.label[d] - miss10[d], 2), 2) == round(miss10[d], 2)   # redoes from the digits shown
out, lev = miss10.abs().idxmax(), ten.feature.abs().idxmax()   # the outlier row and the high-leverage row
p("largest miss of the ten rows / the second largest", f"{miss10[out]:+.2f} ({day(out)}) / {miss10.drop(out).abs().max():.2f}")
p("row with the feature farthest from zero", f"{ten.feature[lev]:+.2f} ({day(lev)})")
p("the ten features without that row: lowest / highest", f"{ten.feature.drop(lev).min():+.2f} / {ten.feature.drop(lev).max():+.2f}")
p("rank of that feature among the year's daily returns (1 = largest)", int((ret.dropna() > ten.feature[lev]).sum()) + 1)

print("\n== the same line trained on other rows: intercept / slope / prediction ==")
sets = {"the ten rows": ten, f"nine rows, without {day(out)}": ten.drop(out),
        f"nine rows, without {day(lev)}": ten.drop(lev), "the year's 250 rows": rows}
for name, d in sets.items():
    a, b, pred = learned(d, x_new)
    p(f"{name} ({len(d)} rows)", f"{a:+.3f} / {b:+.3f} / {pred:+.2f}")
    assert round(round(a, 3) + round(b, 3) * x_new, 2) == round(pred, 2), name   # redoes from three decimals
nine = ten.drop(out)
p(f"nine labels without {day(out)}: sum / average", f"{nine.label.sum():+.2f} / {nine.label.mean():+.2f}")
assert len(rows) == 250
p("the year's rows: first / last / number", f"{rows.index[0]:%d %B %Y} / {rows.index[-1]:%d %B %Y} / {len(rows)}")
aY, bY, predY = learned(rows, x_new)
for d in (out, lev):
    a, b, pred = learned(rows.drop(d), x_new)
    p(f"the year without {day(d)} (249 rows): prediction / change from the year's", f"{pred:+.2f} / {abs(round(pred, 2) - round(predY, 2)):.2f}")
    pred9 = learned(ten.drop(d), x_new)[2]
    p(f"the ten rows without {day(d)}: prediction / change from the ten rows'", f"{pred9:+.2f} / {abs(round(pred9, 2) - round(pred10, 2)):.2f}")

# Every run of ten rows in a row through the year: what the same line learns from each.
runs = pd.DataFrame([learned(rows.iloc[i - 10:i], x_new)[:2] for i in range(10, len(rows) + 1)],
                    index=rows.index[9:], columns=["intercept", "slope"])
assert abs(runs.slope.iloc[-1] - b10) < 1e-12   # the last run is the post's ten rows
p("runs of ten rows in a row in the year", len(runs))
p("slope over those runs: lowest (run ends) / highest (run ends)", f"{runs.slope.min():+.2f} ({day(runs.slope.idxmin())}) / {runs.slope.max():+.2f} ({day(runs.slope.idxmax())})")
p("runs with a slope below zero / above zero", f"{(runs.slope < 0).sum()} / {(runs.slope > 0).sum()}")

# ------------------------------------------------------------ the splits ----
print("\n== the split: 200 training rows and 50 test rows, average miss in percentage points ==")
N_TEST = 50
tr, te = rows.iloc[:-N_TEST], rows.iloc[-N_TEST:]
p("date split: training rows first / last", f"{tr.index[0]:%d %B %Y} / {tr.index[-1]:%d %B %Y} ({len(tr)} rows)")
p("date split: test rows first / last", f"{te.index[0]:%d %B %Y} / {te.index[-1]:%d %B %Y} ({len(te)} rows)")
line_d, guess_d = scores(tr, te)
p("date split: the line / the average guess / difference", f"{line_d:.2f} / {guess_d:.2f} / {abs(round(line_d, 2) - round(guess_d, 2)):.2f}")
p("date split: test rows with a training row dated after them", int((te.index < tr.index.max()).sum()))
p(f"date split: is the {day(lev)} row, the year's largest daily return, a test row", lev in te.index)

shuffled = []
for seed in range(10):
    s_tr, s_te = train_test_split(rows, test_size=N_TEST, shuffle=True, random_state=seed)
    line, guess = scores(s_tr, s_te)
    later = int((s_te.index < s_tr.index.max()).sum())
    shuffled.append((seed, line, guess, later, out in s_te.index, lev in s_te.index))
    p(f"shuffled split, random_state={seed}: line / average guess / test rows before a training row", f"{line:.2f} / {guess:.2f} / {later}")
sh = pd.DataFrame(shuffled, columns=["seed", "line", "guess", "later", "has_out", "has_lev"]).set_index("seed")
lo, hi = sh.line.idxmin(), sh.line.idxmax()
p("ten shuffled splits, the line: lowest (random_state) / highest (random_state)", f"{sh.line[lo]:.2f} ({lo}) / {sh.line[hi]:.2f} ({hi})")
p("average guess in those two splits", f"{sh.guess[lo]:.2f} / {sh.guess[hi]:.2f}")
gap = (sh.line.round(2) - sh.guess.round(2)).abs()
gap_max = max(gap.max(), abs(round(line_d, 2) - round(guess_d, 2)))
p("largest difference between the line and the average guess, eleven splits", f"{gap_max:.2f}")
wide = (sh.line - sh.guess).abs().idxmax()   # before rounding, one split has the largest difference
assert abs(gap[wide] - gap_max) < 1e-9       # and it is the largest of the eleven to two decimals too
p("shuffled split with that largest difference (random_state): line / average guess / difference", f"{sh.line[wide]:.2f} / {sh.guess[wide]:.2f} / {gap[wide]:.2f} ({wide})")
p("shuffled splits with a difference that large, to two decimals", int((gap.round(2) == round(gap_max, 2)).sum()))
spread = round(sh.line[hi], 2) - round(sh.line[lo], 2)
assert sh.line[lo] < line_d < sh.line[hi]   # the date split's score lies between the lowest and highest shuffled scores
p("spread of the scores / largest difference between the two models", f"{spread:.2f} / {gap_max:.2f} = {spread / gap_max:.1f}")
p("average of the ten shuffled scores, the line", f"{sh.line.mean():.2f}")
p(f"shuffled splits with the {day(out)} row / the {day(lev)} row among the test rows", f"{sh.has_out.sum()} / {sh.has_lev.sum()}")
p("fewest test rows dated before a training row, ten shuffled splits", sh.later.min())
first_tr, first_te = train_test_split(rows, test_size=N_TEST, shuffle=True, random_state=0)
p("first shuffled split: test rows dated before its last training row", f"{int((first_te.index < first_tr.index.max()).sum())} of {N_TEST}")

# ------------------------------------------------------------------ charts ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 5.4))
xs = np.array([ten.feature.min() - 1, ten.feature.max() + 1])
ax.scatter(ten.feature, ten.label, color=cs.MAROON, s=44, zorder=3, label="one row: one day")
for (name, d), colour, style in zip(sets.items(), [cs.MAROON, cs.BLUE, cs.AMBER, cs.GREY], ["-", "--", "-.", ":"]):
    a, b, _ = learned(d, x_new)
    ax.plot(xs, a + b * xs, color=colour, lw=2, ls=style, label=minus(f"line trained on {name}: slope {b:+.2f}"))
cs.note(ax, minus(f"{day(out)}: return {ten.feature[out]:+.2f}%, next day {ten.label[out]:+.2f}%"), (ten.feature[out], ten.label[out]), (16, 4))
cs.note(ax, minus(f"{day(lev)}: return {ten.feature[lev]:+.2f}%, next day {ten.label[lev]:+.2f}%"), (ten.feature[lev], ten.label[lev]), (-12, 92))
ax.set_xlim(xs[0], xs[1] + 0.3)
ax.set_ylim(-7.6, 10.5)
ax.yaxis.set_major_locator(plt.MultipleLocator(2))
assert all(-7.6 < a + b * x < 10.5 for a, b, _ in (learned(d, x_new) for d in sets.values()) for x in xs)   # no line leaves the frame
ax.set_xlabel("Nvidia's return that day, the feature (%)")
ax.set_ylabel("Nvidia's return the next day, the label (%)")
cs.title(ax, f"Ten rows to {ten.index[-1].day} {ten.index[-1]:%B} 2026: the same line trained on four sets of rows")
ax.legend()
cs.save(fig, OUT / "ten-rows.svg")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rows.index, rows.close, color=cs.GREY, lw=1.4, label="Nvidia's close, one row per day")
ax.plot(te.index, te.close, color=cs.MAROON, lw=2.6, label=f"date split: the {N_TEST} test rows are the last {N_TEST} days")
ax.scatter(first_te.index, first_te.close, color=cs.BLUE, s=16, zorder=3, label=f"first shuffled split: its {N_TEST} test rows")
cs.note(ax, f"test rows from {day(te.index[0])}", (te.index[0], te.close.iloc[0]), (0, -60))
cs.note(ax, minus(f"{day(lev)}: {ten.feature[lev]:+.2f}% that day"), (lev, rows.close[lev]), (-16, 30))
ax.set_ylim(top=246)   # room for the label above the highest close
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.set_xlabel("Day of the row")
ax.set_ylabel("Nvidia's closing price ($)")
cs.title(ax, "The test rows of two splits of the same 250 rows")
ax.legend()
cs.save(fig, OUT / "two-splits.svg")

# Figure 2: a slider over the 241 runs of ten rows. Step s shows run s's ten dots and its line;
# the page turns the steps into a slider (cs.layers). Without script the chart shows the last run, Table 1.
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
    return svg[:i] + f'<g id="layer-{k}">' + svg[i:j] + "</g>" + svg[j:]


fig, ax = plt.subplots(figsize=(8, 5.4))
lim = np.ceil(max(rows.feature.abs().max(), rows.label.abs().max())) + 0.5
xs = np.array([-lim, lim])
ax.scatter(rows.feature, rows.label, color=cs.GREY, s=10, alpha=0.5, zorder=1, label="_")
for s, end in enumerate(runs.index):
    run = rows.loc[:end].tail(10)
    a, b = runs.intercept[end], runs.slope[end]
    ax.scatter(run.feature, run.label, color=cs.MAROON, s=36, zorder=3, label="_", gid=f"layer-{s}")
    ax.plot(xs, a + b * xs, color=cs.MAROON, lw=2, zorder=2, label="_", gid=f"layer-{s}")
    extra = ", the lowest of the 241" if end == runs.slope.idxmin() else ", the highest of the 241" if end == runs.slope.idxmax() else ""
    ax.annotate(minus(f"ten rows to {day(end)} {end:%Y}: slope {b:+.2f}{extra}"), (0.02, 0.97), xycoords="axes fraction",
                ha="left", va="top", fontsize=9, gid=f"chart-note-run{s}")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("Nvidia's return that day, the feature (%)")
ax.set_ylabel("Nvidia's return the next day, the label (%)")
cs.title(ax, "Every run of ten rows in the year, and the line trained on it")
path = OUT / "every-run.svg"
cs.save(fig, path)
for s in range(len(runs)):
    path.write_text(into_layer(path, f"chart-note-run{s}", s))
cs.layers(path, "Ten rows to", [f"{d.day} {d:%b %Y}" for d in runs.index], start=len(runs) - 1)
