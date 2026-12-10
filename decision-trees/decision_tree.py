# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and the chart for the post "Decision trees: a model made of yes/no questions".

One company: Netflix (NFLX). Each row is one trading day: its feature is that day's return and
its label is whether the next trading day closed higher ("up") or lower ("down"). The Gini
impurity of ten rows and of the two sides of two stated questions is computed with plain pandas;
every tree is scikit-learn's DecisionTreeClassifier.
Prices: one year of closes, adjusted for share splits and dividends, to 21 September 2026, the
last trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/decision-trees/decision_tree.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("decision-trees")


def p(label, value):
    print(f"{label:<78} {value}")


def gini(part):
    """Gini impurity of a group of rows: 1 minus the sum of the squared class shares."""
    return 1 - (part.label.value_counts(normalize=True) ** 2).sum()


def ups(part):
    return int((part.label == "up").sum())


def downs(part):
    return int((part.label == "down").sum())


def right(predictions, part):
    return int((predictions == part.label).sum())


def tree(part, max_depth):
    """The library's decision tree with its default settings, apart from the depth limit."""
    return DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(part[["ret"]], part.label)


day = lambda d: f"{d.day} {d:%b}"
days = lambda idx: ", ".join(day(d) for d in idx)
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["NFLX"]
rows = pd.DataFrame({"close": px, "ret": (px / px.shift(1) - 1) * 100, "next_close": px.shift(-1)})
assert (rows.next_close != rows.close).all()          # no day closes exactly where the day before did
rows["label"] = (rows.next_close > rows.close).map({True: "up", False: "down"})
new = rows.iloc[[-1]]                                 # the last day: a feature, no label yet
year = rows.iloc[1:-1]                                # every day that has a return and a label
ten = year.tail(10)                                   # the post's table

# ------------------------------------------------------------- the ten rows ----
print(f"scikit-learn {sklearn.__version__}")
print("== Table 1: close in dollars, return in percent, the next day ==")
first = rows.index[-12]
p(f"{day(first)}: close (the day before the ten)", f"{px[first]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / next day", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {ten.label[d]}")
d_new = new.index[0]
p(f"{day(d_new)}: close / return / next day", f"{new.close[d_new]:.2f} / {new.ret[d_new]:+.2f} / not known on the post's date")
d, before = ten.index[-1], ten.index[-2]
p(f"{day(d)}: close the day before / that day / return", f"{px[before]:.2f} / {px[d]:.2f} / {round(px[d] / px[before] - 1, 4) * 100:+.2f}%")
p(f"{day(ten.index[0])}: return / next day", f"{ten.ret.iloc[0]:+.2f} / {ten.label.iloc[0]}")

# --------------------------------------------------- Gini impurity by hand ----
print("\n== Gini impurity of the ten rows ==")
n, up, down = len(ten), ups(ten), downs(ten)
g_ten = gini(ten)
p("ten rows: up / down", f"{up} / {down}")
p("Gini = 1 - share of up squared - share of down squared", f"1 - {(up / n) ** 2:.2f} - {(down / n) ** 2:.2f} = {g_ten:.2f}")
assert round(1 - round((up / n) ** 2, 2) - round((down / n) ** 2, 2), 2) == round(g_ten, 2)
p("a group of one class / a half-and-half group", f"{1 - 1 ** 2:.1f} / {1 - 0.5 ** 2 - 0.5 ** 2:.1f}")

print("\n== two stated questions: is the day's return above the threshold? ==")
weighted = {}
for t in [0, -0.50]:
    no, yes = ten[ten.ret <= t], ten[ten.ret > t]
    g_no, g_yes = gini(no), gini(yes)
    shown = len(no) / n * round(g_no, 3) + len(yes) / n * round(g_yes, 3)     # from the three decimals the post shows
    weighted[t] = len(no) / n * g_no + len(yes) / n * g_yes
    assert round(shown, 3) == round(weighted[t], 3)
    p(f"above {t:.2f}? no: rows / up / down / Gini", f"{len(no)} / {ups(no)} / {downs(no)} / {g_no:.3f}")
    p(f"above {t:.2f}? yes: rows / up / down / Gini", f"{len(yes)} / {ups(yes)} / {downs(yes)} / {g_yes:.3f}")
    p(f"above {t:.2f}? weighted Gini impurity", f"{len(no)}/{n} x {g_no:.3f} + {len(yes)}/{n} x {g_yes:.3f} = {weighted[t]:.3f}")
    p(f"above {t:.2f}? lower than the ten rows together by", f"{g_ten - weighted[t]:.3f}")
no = ten[ten.ret <= 0]
p("above 0.00? no side, by hand", f"1 - {(ups(no) / len(no)) ** 2:.4f} - {(downs(no) / len(no)) ** 2:.4f} = {gini(no):.3f}")

# ----------------------------------------- the library's tree, one question ----
print("\n== the library, ten rows, max_depth=1 ==")
one = tree(ten, 1)
t1 = one.tree_.threshold[0]
low, high = ten[ten.ret <= t1], ten[ten.ret > t1]
print(export_text(one, feature_names=["return"]).rstrip())
below, above = low.ret.max(), high.ret.min()          # the two returns the threshold lies between
p("threshold / the two returns next to it / halfway between them", f"{t1:.4f} / {below:.2f} and {above:.2f} / {(below + above) / 2:.4f}")
assert abs(t1 - (below + above) / 2) < 1e-6
assert low.index.equals(ten[ten.ret <= -0.50].index)  # the second stated question is the library's question
g_lib = one.tree_.impurity                            # the library's own Gini impurity: all rows, no side, yes side
p("the library's Gini impurity: ten rows / no side / yes side", f"{g_lib[0]:.3f} / {g_lib[1]:.3f} / {g_lib[2]:.3f}")
assert abs(g_lib[0] - g_ten) < 1e-9 and abs(g_lib[1] - gini(low)) < 1e-9 and abs(g_lib[2] - gini(high)) < 1e-9
says = lambda model, ret: model.predict(pd.DataFrame({"ret": [ret]}))[0]
p("the tree says: no side / yes side", f"{says(one, t1 - 1)} / {says(one, t1 + 1)}")
pred_one = pd.Series(one.predict(ten[["ret"]]), index=ten.index)
p("tree with one question: right / wrong on", f"{right(pred_one, ten)} of {n} / {days(ten.index[pred_one != ten.label])}")
common = ten.label.mode()[0]
p(f'plain rule, always "{common}": right', f"{right(common, ten)} of {n}")

# ------------------------------------------- the library's tree, fully grown ----
print("\n== the library, ten rows, max_depth=None (the default) ==")
full = tree(ten, None)
print(export_text(full, feature_names=["return"]).rstrip())
p("depth / leaves / questions", f"{full.get_depth()} / {full.get_n_leaves()} / {full.tree_.node_count - full.get_n_leaves()}")
leaf = pd.Series(full.apply(ten[["ret"]]), index=ten.index)
for _, part in ten.groupby(leaf, sort=False):
    assert part.label.nunique() == 1                  # every leaf is pure
    p(f"leaf says {part.label.iloc[0]}: rows / days", f"{len(part)} / {days(part.index)}")
pred_full = pd.Series(full.predict(ten[["ret"]]), index=ten.index)
p("fully grown tree: right on its ten training rows", f"{right(pred_full, ten)} of {n}")
p(f"{day(d_new)} ({new.ret[d_new]:+.2f}%): fully grown tree says / tree with one question says", f"{says(full, new.ret[d_new])} / {says(one, new.ret[d_new])}")

# ------------------------------------------------- the year, split by date ----
print("\n== the year: train on the earlier rows, test on the later rows ==")
train, test = year[:"2026-06-30"], year["2026-07-01":]
assert len(train) + len(test) == len(year) and train.index[-1] < test.index[0]
p("rows in the year / first / last", f"{len(year)} / {year.index[0]:%d %B %Y} / {year.index[-1]:%d %B %Y}")
p("training rows / first / last", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test rows / first / last", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
p("training rows: up / down / Gini", f"{ups(train)} / {downs(train)} / {gini(train):.3f}")
p("test rows: up / down", f"{ups(test)} / {downs(test)}")
common = train.label.mode()[0]
assert ups(train) != downs(train)
p(f'plain rule, always "{common}": right on training rows / test rows', f"{right(common, train)} of {len(train)} / {right(common, test)} of {len(test)}")

one_y, full_y = tree(train, 1), tree(train, None)
ty = one_y.tree_.threshold[0]
low, high = train[train.ret <= ty], train[train.ret > ty]
assert ups(low) != downs(low) and ups(high) != downs(high)       # no tied leaf: "the more common class" is one class
p("tree with one question: threshold", f"{ty:.2f}")
p("  no side: rows / up / down / says", f"{len(low)} / {ups(low)} / {downs(low)} / {says(one_y, ty - 1)}")
p("  yes side: rows / up / down / says", f"{len(high)} / {ups(high)} / {downs(high)} / {says(one_y, ty + 1)}")
p("  weighted Gini impurity of its two sides", f"{len(low) / len(train) * gini(low) + len(high) / len(train) * gini(high):.3f}")
p("fully grown tree: depth / leaves / leaves that hold one training row", f"{full_y.get_depth()} / {full_y.get_n_leaves()} / {int((pd.Series(full_y.apply(train[['ret']])).value_counts() == 1).sum())}")
p("fully grown tree: threshold of its first question", f"{full_y.tree_.threshold[0]:.2f}")
for name, model in [("tree with one question", one_y), ("fully grown tree", full_y)]:
    k_train, k_test = right(model.predict(train[["ret"]]), train), right(model.predict(test[["ret"]]), test)
    p(f"{name}: right on training rows / test rows", f"{k_train} of {len(train)} / {k_test} of {len(test)}")
assert right(full_y.predict(train[["ret"]]), train) == len(train)        # the post says: right on every training row

# -------------------------------------------------------------------- chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4))
for name, y, colour in [("up", 1, cs.BLUE), ("down", 0, cs.MAROON)]:
    part = ten[ten.label == name]
    ax.scatter(part.ret, [y] * len(part), s=60, color=colour, alpha=0.8, zorder=3, label=f"the next day closed {name}")
cuts = sorted(t for t in full.tree_.threshold if t != -2)                 # -2 marks a leaf in the library's arrays
ax.vlines(cuts, -0.8, 1.4, color=cs.PURPLE, lw=1.8, label="a threshold of the fully grown tree")
for t in cuts:
    ax.annotate(minus(f"{t:.2f}"), (t, 1.46), ha="center", va="bottom", fontsize=9).set_gid("chart-note")
ax.set_xlim(-6.3, 4.7)
edges = [ax.get_xlim()[0], *cuts, ax.get_xlim()[1]]
for left, right_edge in zip(edges, edges[1:]):                            # what the tree says between two thresholds
    middle = (left + right_edge) / 2
    ax.annotate(f"says {says(full, middle)}", (middle, -0.55), ha="center", va="center", fontsize=9).set_gid("chart-note")
alone = ten.index[-1]                                                     # 18 September: the only row in its leaf
cs.note(ax, minus(f"{day(alone)}: {ten.ret[alone]:+.2f}%\nthe only row in its leaf"), (ten.ret[alone], 1), (0, 52))
ax.set_yticks([0, 1], ["down", "up"])
ax.set_ylim(-0.9, 2.6)                                                    # room above the dots for the label
ax.grid(False)
ax.set_xlabel("Netflix's return that day (%)")
ax.set_ylabel("The next day closed")
cs.title(ax, "Ten rows of Netflix: the four thresholds of the fully grown tree")
ax.legend()
cs.save(fig, OUT / "ten-rows.svg")

# ------------------------------------------------ the reading map beside the text ----
# The fully grown tree on the ten rows, drawn top down with every leaf on the bottom row: each question
# node has the gid cell-1-k (k in the order of the library's nodes), each leaf cell-0-k (k from the
# lowest returns to the highest), and each leaf lists its days, one per line, so the page can outline
# what a phrase in the text names. Sizes are in inches (aspect equal), so the type fits the boxes. No title.
t_ = full.tree_
leaves = sorted((i for i in range(t_.node_count) if t_.children_left[i] == -1),
                key=lambda i: ten.ret[leaf == i].min())
questions = [i for i in range(t_.node_count) if t_.children_left[i] != -1]
depth = {0: 0}
for i in range(t_.node_count):
    for ch in (t_.children_left[i], t_.children_right[i]):
        if ch != -1:
            depth[ch] = depth[i] + 1
COL, LW, LH, QW, QH, ROW = 0.68, 0.63, 1.4, 0.66, 0.48, 0.74      # leaf column step, box sizes, question row step
xpos = {i: COL / 2 + k * COL for k, i in enumerate(leaves)}    # leaves left to right, lowest return first
for i in sorted(questions, key=lambda i: -depth[i]):             # a question sits above the middle of its children
    xpos[i] = (xpos[t_.children_left[i]] + xpos[t_.children_right[i]]) / 2
top = LH + 0.25 + ROW * max(depth[i] for i in questions) + QH / 2
ypos = {i: top - depth[i] * ROW for i in questions}
fig, ax = plt.subplots(figsize=(3.4, 3.8))
for i in questions:
    x, y = xpos[i], ypos[i]
    ax.add_patch(plt.Rectangle((x - QW / 2, y - QH / 2), QW, QH, facecolor=cs.GREY, alpha=0.15, edgecolor=cs.GREY,
                               lw=0.8, gid=f"cell-1-{questions.index(i)}"))
    ax.text(x, y, minus(f"above\n{t_.threshold[i]:.2f}?"), ha="center", va="center", fontsize=12, linespacing=1.15)
    for ch, answer in ((t_.children_left[i], "no"), (t_.children_right[i], "yes")):
        y2 = LH if ch in leaves else ypos[ch] + QH / 2
        ax.plot([x, xpos[ch]], [y - QH / 2, y2], color=cs.GREY, lw=0.8)
        mx, my = (x + xpos[ch]) / 2, (y - QH / 2 + y2) / 2
        ax.text(mx + (-0.06 if answer == "no" else 0.06), my, answer, fontsize=10.5, color=cs.GREY,
                ha="right" if answer == "no" else "left", va="center")
for k, i in enumerate(leaves):
    part = ten[leaf == i]
    says_i = part.label.iloc[0]
    colour = cs.BLUE if says_i == "up" else cs.MAROON
    ax.add_patch(plt.Rectangle((xpos[i] - LW / 2, 0), LW, LH, facecolor=colour, alpha=0.12, edgecolor=colour,
                               lw=0.8, gid=f"cell-0-{k}"))
    ax.text(xpos[i], LH - 0.08, says_i, ha="center", va="top", fontsize=12.5, fontweight="bold", color=colour)
    ax.text(xpos[i], LH - 0.34, "\n".join(day(d) for d in part.index), ha="center", va="top", fontsize=11, linespacing=1.25)
ax.set_xlim(-0.02, COL * len(leaves) + 0.02)
ax.set_ylim(-0.02, top + QH / 2 + 0.02)
ax.set_aspect("equal")
ax.axis("off")
cs.save(fig, OUT / "map.svg")
