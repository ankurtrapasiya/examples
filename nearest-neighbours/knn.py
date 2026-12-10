# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and the chart for the post "Nearest neighbours: predict what similar past cases did".

One company: Tesla (TSLA). Each row is one trading day: its two features are that day's return
and the return of the day before, and its label is the next trading day's return. The distances
from one new row to ten training rows are computed with plain numpy and checked against the
library's own search; every model is scikit-learn's KNeighborsRegressor or KNeighborsClassifier.
Prices: one year of closes, adjusted for dividends, to 25 September 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/nearest-neighbours/knn.py
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("nearest-neighbours")
FEATURES = ["ret", "before"]


def p(label, value):
    print(f"{label:<78} {value}")


def mse(label, prediction):
    return float(((label - prediction) ** 2).mean())


day = lambda d: f"{d.day} {d:%b}"
days = lambda idx: ", ".join(day(d) for d in idx)
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent and features to two decimals, as the post's tables show them.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["TSLA"]
ret = ((px / px.shift(1) - 1) * 100).round(2)
rows = pd.DataFrame({"close": px, "ret": ret, "before": ret.shift(1), "label": ret.shift(-1)})
new = rows.iloc[[-1]]                                 # the last day: features, no label yet
year = rows.dropna()                                  # every day with both features and a label
ten = year.tail(10)                                   # the post's training rows
assert new.index[0] > ten.index[-1]

# ------------------------------------------------------------- the ten rows ----
print(f"scikit-learn {sklearn.__version__}")
print("== Table 1: close in dollars; return, day before and next return in percent ==")
for d in rows.index[-13:-11]:
    p(f"{day(d)}: close / return", f"{px[d]:.2f} / {ret[d]:+.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / day before / next return", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {ten.before[d]:+.2f} / {ten.label[d]:+.2f}")
dn = new.index[0]
p(f"{day(dn)}: close / return / day before / next return", f"{new.close[dn]:.2f} / {new.ret[dn]:+.2f} / {new.before[dn]:+.2f} / not known on the post's date")
prev = rows.index[-2]
p(f"{day(dn)}: close the day before / that day / return", f"{px[prev]:.2f} / {px[dn]:.2f} / {round(px[dn] / px[prev] - 1, 4) * 100:+.2f}%")

# ------------------------------------------------ distances to the new row ----
print("\n== Table 2: distance from the new row to each training row ==")
X, y, q = ten[FEATURES].to_numpy(), ten.label.to_numpy(), new[FEATURES].to_numpy()
gaps = X - q
dist = np.sqrt((gaps ** 2).sum(axis=1))
order = np.argsort(dist)
assert len(set(np.round(dist, 2))) == len(dist)       # no two rows at the same distance: the order is clear
rank = pd.Series(np.empty(len(dist), int), index=ten.index)
rank.iloc[order] = np.arange(1, len(dist) + 1)
for i, d in enumerate(ten.index):
    p(f"{day(d)}: gap 1 / gap 2 / distance / rank / next return", f"{gaps[i, 0]:+.2f} / {gaps[i, 1]:+.2f} / {dist[i]:.2f} / {rank[d]} / {y[i]:+.2f}")
i = order[0]
g1, g2 = abs(gaps[i, 0]), abs(gaps[i, 1])
p(f"nearest, {day(ten.index[i])}: gap squared 1 / 2 / sum / distance", f"{g1 ** 2:.4f} / {g2 ** 2:.4f} / {g1 ** 2 + g2 ** 2:.4f} / {np.sqrt(g1 ** 2 + g2 ** 2):.2f}")

# The library's own search gives the same distances and the same order.
knn3 = KNeighborsRegressor(n_neighbors=3).fit(X, y)
lib_dist, lib_idx = knn3.kneighbors(q, n_neighbors=10)
assert np.allclose(lib_dist[0], dist[order]) and (lib_idx[0] == order).all()
p("the library's metric", knn3.effective_metric_)

# ------------------------------------------------------- the prediction ----
print("\n== the prediction for the new row ==")
near = order[:3]
p("three nearest: days / labels", f"{days(ten.index[near])} / {' '.join(f'{v:+.2f}' for v in y[near])}")
avg3 = y[near].mean()
p("average of their labels: sum / 3 = prediction", f"{y[near].sum():.2f} / 3 = {avg3:.4f}")
assert abs(knn3.predict(q)[0] - avg3) < 1e-12
classes = np.where(y > 0, "up", "down")
assert (y != 0).all()
clf = KNeighborsClassifier(n_neighbors=3).fit(X, classes)
p("classes of the three nearest / classifier says / share of down", f"{' '.join(classes[near])} / {clf.predict(q)[0]} / {clf.predict_proba(q)[0][list(clf.classes_).index('down')]:.4f}")

print("\n== Table 3: the prediction for the new row by k ==")
for k in [1, 3, 5, 10]:
    pred = KNeighborsRegressor(n_neighbors=k).fit(X, y).predict(q)[0]
    assert abs(pred - y[order[:k]].mean()) < 1e-12
    p(f"k = {k}: neighbours' labels sum / prediction / lowest and highest label", f"{y[order[:k]].sum():+.2f} / {pred:+.4f} / {y[order[:k]].min():+.2f} and {y[order[:k]].max():+.2f}")
    assert y[order[:k]].min() <= pred <= y[order[:k]].max()
p("average label of the ten training rows (the average guess)", f"{y.mean():+.4f}")

# --------------------------------------------------- a feature in dollars ----
print("\n== Table 4: features return and close, raw and standardised ==")
F2 = ["ret", "close"]
X2, q2 = ten[F2].to_numpy(), new[F2].to_numpy()
g = X2 - q2
raw = np.sqrt((g ** 2).sum(axis=1))
scaler = StandardScaler().fit(X2)                      # mean and spread of the ten training rows only
mean, spread = scaler.mean_, scaler.scale_
assert np.allclose(spread, X2.std(axis=0))             # the library's spread is the standard deviation with n
p("training rows: mean of return / of close", f"{mean[0]:.3f} / {mean[1]:.2f}")
p("training rows: spread (standard deviation) of return / of close", f"{spread[0]:.3f} / {spread[1]:.2f}")
sg = g / spread                                        # the mean cancels in a gap; only the spread is left
scaled = np.sqrt((sg ** 2).sum(axis=1))
assert np.allclose(scaled, np.sqrt(((scaler.transform(X2) - scaler.transform(q2)) ** 2).sum(axis=1)))
for i, d in enumerate(ten.index):
    p(f"{day(d)}: return gap / close gap / raw distance / scaled distance", f"{g[i, 0]:+.2f} / {g[i, 1]:+.2f} / {raw[i]:.2f} / {scaled[i]:.2f}")
raw3, sc3 = np.argsort(raw)[:3], np.argsort(scaled)[:3]
lib_raw = KNeighborsRegressor(n_neighbors=3).fit(X2, y).kneighbors(q2)[1][0]
lib_sc = KNeighborsRegressor(n_neighbors=3).fit(scaler.transform(X2), y).kneighbors(scaler.transform(q2))[1][0]
assert (lib_raw == raw3).all() and (lib_sc == sc3).all()
p("three nearest, raw / standardised", f"{days(ten.index[raw3])} / {days(ten.index[sc3])}")
p("rank of the largest return gap: raw / standardised",
  f"{int(np.argsort(np.argsort(raw))[np.argmax(abs(g[:, 0]))]) + 1} / {int(np.argsort(np.argsort(scaled))[np.argmax(abs(g[:, 0]))]) + 1}")
j = raw3[0]
p(f"{day(ten.index[j])}: raw = sqrt(gap1^2 + gap2^2)", f"sqrt({g[j, 0] ** 2:.4f} + {g[j, 1] ** 2:.4f}) = {raw[j]:.2f}")
p(f"{day(ten.index[j])}: gaps over spreads / scaled distance", f"{sg[j, 0]:+.2f} / {sg[j, 1]:+.2f} / {scaled[j]:.2f}")
assert round(np.sqrt(round(sg[j, 0], 2) ** 2 + round(sg[j, 1], 2) ** 2), 2) == round(scaled[j], 2)
p("prediction k = 3: raw / standardised", f"{y[raw3].mean():+.4f} / {y[sc3].mean():+.4f}")

# ------------------------------------------------- the year, split by date ----
print("\n== the year: train on the earlier rows, test on the later rows ==")
train, test = year[:"2026-06-30"], year["2026-07-01":]
assert len(train) + len(test) == len(year) and train.index[-1] < test.index[0]
p("rows in the year / first / last", f"{len(year)} / {year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y}")
p("training rows / first / last", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows / first / last", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("training rows: spread of return / of day before", f"{train.ret.std(ddof=0):.2f} / {train.before.std(ddof=0):.2f}")
assert not train[FEATURES].duplicated().any()          # no two training rows share a point: k = 1 finds each row itself
guess = train.label.mean()
p("average guess: training rows / test rows (MSE)", f"{mse(train.label, guess):.2f} / {mse(test.label, guess):.2f}")
for k in [1, 50]:
    m = KNeighborsRegressor(n_neighbors=k).fit(train[FEATURES], train.label)
    p(f"k = {k}: MSE on training rows / test rows", f"{mse(train.label, m.predict(train[FEATURES])):.2f} / {mse(test.label, m.predict(test[FEATURES])):.2f}")

# -------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 6))
for name, colour in [("up", cs.BLUE), ("down", cs.MAROON)]:
    part = ten[classes == name]
    ax.scatter(part.ret, part.before, s=60, color=colour, alpha=0.85, zorder=3, label=f"a training row: the next day closed {name}")
ax.scatter(q[0, 0], q[0, 1], s=140, marker="*", color=cs.PURPLE, zorder=4, label="the new row, 25 September")
for i in near:
    ax.plot([q[0, 0], X[i, 0]], [q[0, 1], X[i, 1]], color=cs.GREY, lw=1, zorder=2, label="_")
r3 = dist[order[2]]
ax.add_patch(plt.Circle((q[0, 0], q[0, 1]), r3, fill=False, ls="--", color=cs.PURPLE, lw=1.2))
offsets = [(-20, 30), (40, -8), (-30, -26)]
for i, off in zip(near, offsets):
    cs.note(ax, minus(f"{day(ten.index[i])}: {dist[i]:.2f} away"), (X[i, 0], X[i, 1]), off, dot=False)
far = order[-1]
cs.note(ax, minus(f"{day(ten.index[far])}: {dist[far]:.2f} away"), (X[far, 0], X[far, 1]), (-10, -30), dot=False)
ax.set_aspect("equal")                                  # one percentage point is as long across as up, as in the distance
ax.set_xlim(-3.6, 4.0)
ax.set_ylim(-2.6, 4.0)
ax.set_xlabel("Tesla's return that day (%)")
ax.set_ylabel("Tesla's return the day before (%)")
cs.title(ax, "Ten rows of Tesla and the three nearest to 25 September")
ax.legend()
cs.save(fig, OUT / "ten-rows.svg")

# ------------------------------------------------ the reading map beside the text ----
# The ten training rows and the new row, each dot labelled with its day. Around each training dot an
# invisible square has the gid cell-0-k (k = the row's place in Table 1, 11 Sep first), so the page can
# outline the dot a phrase in the text names. No title: the page labels it.
fig, ax = plt.subplots(figsize=(4.4, 4.0))
H = 0.3                                                  # half the side of the square around a dot
LEFT, BELOW, ABOVE = {14}, {11}, {24}                    # labels moved so they do not touch a nearby dot
for k, d in enumerate(ten.index):
    x, y = ten.ret[d], ten.before[d]
    ax.add_patch(plt.Rectangle((x - H, y - H), 2 * H, 2 * H, facecolor=cs.GREY, alpha=0, edgecolor="none", gid=f"cell-0-{k}"))
    ax.scatter(x, y, s=70, color=cs.BLUE if classes[k] == "up" else cs.MAROON, zorder=3, label="_")
    dx = 0 if d.day in ABOVE else -0.34 if d.day in LEFT else 0.34
    dy = 0.25 if d.day in ABOVE else -0.1 if d.day in BELOW else 0.1
    ax.text(x + dx, y + dy, str(d.day), fontsize=17, ha="center" if d.day in ABOVE else "right" if d.day in LEFT else "left",
            va="top" if d.day in BELOW else "bottom")
ax.scatter(q[0, 0], q[0, 1], s=170, marker="*", color=cs.PURPLE, zorder=4, label="_")
ax.text(q[0, 0] - 0.34, q[0, 1] - 0.1, str(new.index[0].day), fontsize=17, ha="right", va="top", color=cs.PURPLE)
ax.set_aspect("equal")
ax.set_xlim(-2.9, 3.9)
ax.set_ylim(-2.3, 3.8)
ax.axhline(0, color=cs.GREY, lw=0.6, zorder=1)
ax.axvline(0, color=cs.GREY, lw=0.6, zorder=1)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("Return that day (%)", fontsize=16)
ax.set_ylabel("Return the day before (%)", fontsize=16)
cs.save(fig, OUT / "map.svg")

# ------------------------------------------------ Figure 2: a slider over k ----
# The ten rows again; step k rings the k nearest rows, joins them to 25 September and labels the
# prediction. The page turns the steps into a slider (cs.layers); without script the chart shows k = 1.
KS = [1, 3, 5, 10]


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


fig, ax = plt.subplots(figsize=(8, 6))
for name, colour in [("up", cs.BLUE), ("down", cs.MAROON)]:
    part = ten[classes == name]
    ax.scatter(part.ret, part.before, s=60, color=colour, alpha=0.85, zorder=3, label=f"a training row: the next day closed {name}")
ax.scatter(q[0, 0], q[0, 1], s=140, marker="*", color=cs.PURPLE, zorder=4, label="the new row, 25 September")
for i, d in enumerate(ten.index):
    off = (-11, 0) if d.day == 14 else (0, 11) if d.day == 24 else (0, -12) if d.day == 11 else (11, 0)
    ax.annotate(day(d), (X[i, 0], X[i, 1]), xytext=off, textcoords="offset points", fontsize=8,
                ha="right" if off[0] < 0 else "left" if off[0] > 0 else "center",
                va="top" if off[1] < 0 else "bottom" if off[1] > 0 else "center")
for s, k in enumerate(KS):
    nk = order[:k]
    ax.scatter(X[nk, 0], X[nk, 1], s=260, facecolors="none", edgecolors=cs.PURPLE, lw=1.4, zorder=2, label="_", gid=f"layer-{s}")
    for i in nk:
        ax.plot([q[0, 0], X[i, 0]], [q[0, 1], X[i, 1]], color=cs.GREY, lw=1, zorder=1, label="_", gid=f"layer-{s}")
    pred = ten.label.to_numpy()[nk].mean()
    p(f"Figure 2, k = {k}: nearest days / prediction", f"{days(ten.index[nk])} / {pred:+.2f}")
    ax.annotate(minus(f"k = {k}: the prediction for 25 September is {pred:+.2f}%"), (0.02, 0.03), xycoords="axes fraction",
                ha="left", va="bottom", fontsize=9, gid=f"chart-note-k{k}")
ax.set_aspect("equal")
ax.set_xlim(-3.6, 4.2)
ax.set_ylim(-3.0, 4.8)                                  # room for the legend above the rows
ax.set_xlabel("Tesla's return that day (%)")
ax.set_ylabel("Tesla's return the day before (%)")
cs.title(ax, "The k nearest rows to 25 September and the prediction")
ax.legend()
path = OUT / "k-slider.svg"
cs.save(fig, path)
for s, k in enumerate(KS):
    into_layer(path, f"chart-note-k{k}", s)
cs.layers(path, "Neighbours:", KS, start=0)
