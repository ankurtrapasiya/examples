# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib", "scikit-learn"]
# ///
"""Numbers and charts for the post "What machine learning is: rules learned from examples".

One company: Apple (AAPL). One example is one trading day: its feature is that day's return and
its label is whether the next trading day closed higher ("up") or lower ("down"). A rule a person
writes (threshold 0) is set beside the rule a one-question decision tree learns from the examples.
Prices: one year of adjusted closes to 31 August 2026, the last trading day before the post's
date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept in prices.csv next
to this file, so the numbers never move.
Run:  uv run examples/what-is-machine-learning/learned_rule.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("what-is-machine-learning")


def p(label, value):
    print(f"{label:<74} {value}")


def learn(examples):
    """The library's decision tree, limited to one question, trained on the examples."""
    return DecisionTreeClassifier(max_depth=1, random_state=0).fit(examples[["ret"]], examples.label)


def right(predictions, examples):
    return int((predictions == examples.label).sum())


def person_rule(examples):
    """The rule a person writes: a return of 0 or lower says "up", a rise says "down"."""
    return examples.ret.le(0).map({True: "up", False: "down"})


def says(model, ret):
    """The model's prediction for one return."""
    return model.predict(pd.DataFrame({"ret": [ret]}))[0]


def sides(model, examples):
    """The learned threshold, with the examples at or below it and above it."""
    t = model.tree_.threshold[0]
    return t, examples[examples.ret <= t], examples[examples.ret > t]


day = lambda d: f"{d.day} {d:%b}"
days = lambda idx: ", ".join(day(d) for d in idx)
minus = lambda s: s.replace("-", "−")   # chart labels use the same minus sign as the axis ticks

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)["AAPL"]
rows = pd.DataFrame({"close": px, "ret": (px / px.shift(1) - 1) * 100, "next_close": px.shift(-1)})
assert (rows.next_close != rows.close).all()          # no day closes exactly where the day before did
rows["label"] = (rows.next_close > rows.close).map({True: "up", False: "down"})
new = rows.iloc[[-1]]                                 # the last day: a feature, no label yet
examples = rows.iloc[1:-1]                            # every day that has a return and a label
ten = examples.tail(10)                               # the post's table

# ------------------------------------------------------------ the ten examples ----
print(f"scikit-learn {sklearn.__version__}")
print("== Table 1: close in dollars, return in percent, the next day ==")
first = rows.index[-12]
p(f"{day(first)}: close (the day before the ten)", f"{px[first]:.2f}")
for d in ten.index:
    p(f"{day(d)}: close / return / next day", f"{ten.close[d]:.2f} / {ten.ret[d]:+.2f} / {ten.label[d]}")
d_new = new.index[0]
p(f"{day(d_new)}: close / return / next day", f"{new.close[d_new]:.2f} / {new.ret[d_new]:+.2f} / not known on the post's date")
d = ten.index[-1]
p(f"{day(d)}: close the day before / that day / return", f"{px[ten.index[-2]]:.2f} / {px[d]:.2f} / {round(px[d] / px[ten.index[-2]] - 1, 4) * 100:+.2f}%")
p("ten examples: up / down", f"{(ten.label == 'up').sum()} / {(ten.label == 'down').sum()}")

print("\n== ten examples: three rules ==")
person10 = person_rule(ten)
p("person's rule (0 or lower: up, else down): right / wrong on", f"{right(person10, ten)} of 10 / {days(ten.index[person10 != ten.label])}")
p('always "up": right / wrong on', f"{right('up', ten)} of 10 / {days(ten.index[ten.label != 'up'])}")
model10 = learn(ten)
t10, low10, high10 = sides(model10, ten)
learned10 = pd.Series(model10.predict(ten[["ret"]]), index=ten.index)
print(export_text(model10, feature_names=["return"]).rstrip())
p("learned threshold", f"{t10:.2f}")
below, above = low10.ret.max(), high10.ret.min()      # the two returns the threshold lies between
p("the two returns next to the threshold / halfway between them", f"{below:.2f} and {above:.2f} / {(round(below, 2) + round(above, 2)) / 2:.2f}")
assert round((round(below, 2) + round(above, 2)) / 2, 2) == round(t10, 2)
p("at or below the threshold: examples / up / down / the rule says", f"{len(low10)} / {(low10.label == 'up').sum()} / {(low10.label == 'down').sum()} / {says(model10, t10 - 1)}")
p("above the threshold: examples / up / down / the rule says", f"{len(high10)} / {(high10.label == 'up').sum()} / {(high10.label == 'down').sum()} / {says(model10, t10 + 1)}")
p("learned rule: right / wrong on", f"{right(learned10, ten)} of 10 / {days(ten.index[learned10 != ten.label])}")
p(f"{day(d_new)} ({new.ret[d_new]:+.2f}%): person's rule says / learned rule says", f"{person_rule(new)[d_new]} / {says(model10, new.ret[d_new])}")

# -------------------------------------------------- the year, split by date ----
print("\n== the year: train on the earlier days, test on the later days ==")
train, test = examples[:"2026-05-31"], examples["2026-06-01":]
assert len(train) + len(test) == len(examples) and train.index[-1] < test.index[0]
p("examples in the year / first / last", f"{len(examples)} / {examples.index[0]:%d %B %Y} / {examples.index[-1]:%d %B %Y}")
p("training set: examples / first / last", f"{len(train)} / {train.index[0]:%d %B %Y} / {train.index[-1]:%d %B %Y}")
p("test set: examples / first / last", f"{len(test)} / {test.index[0]:%d %B %Y} / {test.index[-1]:%d %B %Y}")
model = learn(train)
t, low, high = sides(model, train)
print(export_text(model, feature_names=["return"]).rstrip())
p("learned threshold", f"{t:.2f}")
p("the two returns next to the threshold", f"{low.ret.max():.2f} and {high.ret.min():.2f}")
p("at or below the threshold: examples / up / down / the rule says", f"{len(low)} / {(low.label == 'up').sum()} / {(low.label == 'down').sum()} / {says(model, t - 1)}")
p("above the threshold: examples / up / down / the rule says", f"{len(high)} / {(high.label == 'up').sum()} / {(high.label == 'down').sum()} / {says(model, t + 1)}")
assert len(low) + len(high) == len(train)
same = bool((model.predict(examples[["ret"]]) == "up").all())
p('the learned rule says "up" for every example of the year', same)
assert same                                           # the post says so: its row in the table is also "always up"
for name, part in [("training set", train), ("test set", test)]:
    n = len(part)
    scores = {"person's rule": right(person_rule(part), part), "learned rule": right(model.predict(part[["ret"]]), part), 'always "up"': right("up", part)}
    for rule, k in scores.items():
        p(f"{name}: {rule} right", f"{k} of {n} = {k / n * 100:.1f}%")
says_down = int((person_rule(test) == "down").sum())
p("test set: person's rule says down on / learned rule says down on", f"{says_down} of {len(test)} / {int((model.predict(test[['ret']]) == 'down').sum())} of {len(test)}")
# The tree scores a threshold by Gini impurity, not by the count of right answers: this other rule has more of them on the training set.
def other_rule(part):
    return (part.ret <= -0.29).map({True: "down", False: "up"})


under, over = train[train.ret <= -0.29], train[train.ret > -0.29]
p("rule with threshold -0.29: at or below it, examples / down", f"{len(under)} / {(under.label == 'down').sum()}")
p("rule with threshold -0.29: above it, examples / up", f"{len(over)} / {(over.label == 'up').sum()}")
p("rule with threshold -0.29: right on the training set / on the test set", f"{right(other_rule(train), train)} of {len(train)} / {right(other_rule(test), test)} of {len(test)}")
assert right(other_rule(train), train) > right(model.predict(train[["ret"]]), train)
p("training set: up / down", f"{(train.label == 'up').sum()} / {(train.label == 'down').sum()}")
p("test set: up / down", f"{(test.label == 'up').sum()} / {(test.label == 'down').sum()}")
assert (train.label == "up").sum() == (low.label == "up").sum() + (high.label == "up").sum()
for name in ["up", "down"]:
    part = high[high.label == name].ret
    p(f"training set, above the threshold: returns of the days followed by {name}", f"{part.min():+.2f} to {part.max():+.2f}")
# Days whose return is the same to two decimals and whose labels differ.
both = train.assign(ret2=train.ret.round(2)).groupby("ret2").filter(lambda g: g.label.nunique() == 2)
p("training set: returns (two decimals) that come with both labels / days", f"{both.ret2.nunique()} / {len(both)}")
pair = both[both.ret2 == both.ret2[both.ret2.abs().idxmax()]]      # the largest of them
for d in pair.index:
    p(f"  the largest such return: {d:%d %B %Y}", f"{pair.ret[d]:+.2f} / {pair.label[d]}")

# ---------------------------------------------------------------------- charts ----
cs.apply()


def strip(ax, part, size):
    """One dot for each example: its return across, its label as the row."""
    for name, y, colour in [("up", 1, cs.BLUE), ("down", 0, cs.MAROON)]:
        sub = part[part.label == name]
        ax.scatter(sub.ret, [y] * len(sub), s=size, color=colour, alpha=0.75, zorder=3, label=f"the next day closed {name}")
    ax.set_yticks([0, 1], ["down", "up"])
    ax.set_ylim(-0.7, 1.7)
    ax.grid(False)
    ax.set_xlabel("Apple's return that day (%)")
    ax.set_ylabel("The next day closed")


fig, ax = plt.subplots(figsize=(8, 3.8))
strip(ax, ten, 60)
ax.axvline(0, color=cs.GREY, lw=1.8, ls="--", label="the person's threshold, 0")
ax.axvline(t10, color=cs.PURPLE, lw=2, label=f"the learned threshold, {t10:.2f}")
for d in ten.index[learned10 != ten.label]:        # the two examples the learned rule gets wrong
    cs.note(ax, minus(f"{day(d)}: {ten.ret[d]:+.2f}%"), (ten.ret[d], 0), (10, -22))
ax.set_ylim(-0.9, 2.6)                             # room above the dots for the legend
cs.title(ax, "Ten examples: the person's threshold and the learned threshold")
ax.legend()
cs.save(fig, OUT / "ten-examples.svg")

fig, ax = plt.subplots(figsize=(8, 3.8))
strip(ax, train, 26)
ax.axvline(t, color=cs.PURPLE, lw=2, label=minus(f"the learned threshold, {t:.2f}"))
cs.note(ax, f"{len(low)} examples: {(low.label == 'up').sum()} up, {(low.label == 'down').sum()} down", (t - 0.05, 0.5), (-12, 0), dot=False)
cs.note(ax, f"{len(high)} examples: {(high.label == 'up').sum()} up, {(high.label == 'down').sum()} down", (t + 0.05, 0.5), (12, 0), dot=False)
cs.title(ax, f"The training set: {len(train)} examples and the threshold the model learned")
ax.legend()
cs.save(fig, OUT / "training-set.svg")
