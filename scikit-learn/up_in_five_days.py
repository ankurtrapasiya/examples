# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4", "pandas==3.0.6", "matplotlib==3.11.2", "scikit-learn==1.9.1"]
# ///
"""Numbers and chart for the post "Building models with scikit-learn".

One company: Morgan Stanley (MS). Prices: one year of adjusted closes to 14 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py
and kept in prices.csv next to this file, so the numbers never move.
The question: from what is known at a day's close, will the close five trading days later be higher?
Run:  uv run examples/scikit-learn/up_in_five_days.py
"""
import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("scikit-learn")


def p(label, value):
    print(f"{label:<70} {value}")


day = lambda d: f"{d.day} {d:%b} {d.year}"
p("scikit-learn version", sklearn.__version__)

# Prices to the cent, as the post's table shows them, so a reader can redo every number.
close = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True)["MS"].round(2)
ret = close.pct_change() * 100                                     # the day's return, percent
df = pd.DataFrame({
    "close": close,
    "ret_1d": ret,                                                 # today's return
    "ret_5d": (close / close.shift(5) - 1) * 100,                  # return over the last five days
    "vol_20d": ret.rolling(20).std(),                              # spread of the last 20 daily returns
    "close_5d_later": close.shift(-5),
})
df["up"] = (df["close_5d_later"] > df["close"]).astype(int)       # label: 1 if higher five days later
df = df.dropna()
FEATURES = ["ret_1d", "ret_5d", "vol_20d"]
X, y = df[FEATURES], df["up"]
p("prices: first / last day / number of days", f"{day(close.index[0])} / {day(close.index[-1])} / {len(close)}")
p("rows with all three features and a label: first / last / number", f"{day(df.index[0])} / {day(df.index[-1])} / {len(df)}")
p("days the close was unchanged from the day before", f"{(ret == 0).sum()} ({', '.join(day(d) for d in ret[ret == 0].index)})")

# Date split: the last 60 rows are the test rows; the 5 rows before them are left out, because
# their labels need closes from the test days.
GAP, N_TEST = 5, 60
test = df.iloc[-N_TEST:]
train = df.iloc[: -N_TEST - GAP]
X_tr, y_tr, X_te, y_te = train[FEATURES], train["up"], test[FEATURES], test["up"]
p("training rows: first / last / number", f"{day(train.index[0])} / {day(train.index[-1])} / {len(train)}")
p("rows left out between them", GAP)
p("test rows: first / last / number", f"{day(test.index[0])} / {day(test.index[-1])} / {len(test)}")
p("share of 'up' labels: training / test (%)", f"{y_tr.mean() * 100:.1f} / {y_te.mean() * 100:.1f}")
p("'up' labels: training / test (count)", f"{y_tr.sum()} of {len(y_tr)} / {y_te.sum()} of {len(y_te)}")

# ------------------------------------------------------------ Table 1 ----
print("\n== Table 1: the first ten test rows ==")
ten = test.head(10)
for d, r in ten.iterrows():
    p(f"{day(d)}: close, ret_1d, ret_5d, vol_20d, close 5 days later, up",
      f"{r.close:.2f} {r.ret_1d:+.2f} {r.ret_5d:+.2f} {r.vol_20d:.2f} {r.close_5d_later:.2f} {int(r.up)}")
d0, d1, d5 = ten.index[0], ten.index[1], ten.index[5]
prev = close.index[close.index.get_loc(d1) - 1]
p(f"{day(d1)}: return = close / close the day before - 1", f"{close[d1]:.2f} / {close[prev]:.2f} - 1 = {(close[d1] / close[prev] - 1) * 100:+.2f}%")
p(f"{day(d5)}: 5-day return = close / close of {day(d0)} - 1", f"{close[d5]:.2f} / {close[d0]:.2f} - 1 = {(close[d5] / close[d0] - 1) * 100:+.2f}%")
p(f"{day(d0)}: label: close five days later ({day(d5)}) vs close", f"{close[d5]:.2f} vs {close[d0]:.2f} -> up = {int(close[d5] > close[d0])}")
assert ten.index[5] == d5 and abs(ten.ret_5d[d5] - (close[d5] / close[d0] - 1) * 100) < 1e-9
assert ten.close_5d_later[d0] == close[d5]

# --------------------------------------------- estimator: fit, predict ----
print("\n== estimator: the plain rule and the pipeline ==")
rule = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]).fit(X_tr, y_tr)
p("plain rule: class it always predicts", int(rule.predict(X_te)[0]))
p("plain rule: predict_proba for 'up' on every row", f"{rule.predict_proba(X_te)[0, 1]:.3f}")
sc = pipe.named_steps["scale"]
for i, f in enumerate(FEATURES):
    p(f"scaler learned on training rows: {f} mean / standard deviation", f"{sc.mean_[i]:.3f} / {sc.scale_[i]:.3f}")
z = (ten.vol_20d[d0] - sc.mean_[2]) / sc.scale_[2]
p(f"{day(d0)}: vol_20d scaled = (value - mean) / sd", f"({ten.vol_20d[d0]:.2f} - {sc.mean_[2]:.3f}) / {sc.scale_[2]:.3f} = {z:+.2f}")
assert abs(z - sc.transform(X_te.loc[[d0]])[0, 2]) < 1e-9
assert abs(sc.scale_[2] - X_tr.vol_20d.std(ddof=0)) < 1e-9          # the scaler divides by n
p(f"{day(d0)}: model's chance of 'up' / prediction", f"{pipe.predict_proba(X_te.loc[[d0]])[0, 1]:.3f} / {pipe.predict(X_te.loc[[d0]])[0]}")
for d in ten.index:
    p(f"  {day(d)}: chance of up, prediction, label", f"{pipe.predict_proba(X_te.loc[[d]])[0, 1]:.3f} {pipe.predict(X_te.loc[[d]])[0]} {y_te[d]}")
proba_all = pipe.predict_proba(X_te)[:, 1]
assert ((proba_all > 0.5).astype(int) == pipe.predict(X_te)).all()   # predict = chance of up above 0.5
p("predict says 'up' exactly when the chance of up is above 0.5 (all test rows)", True)
p("ten rows: predictions right, model / plain rule",
  f"{(pipe.predict(X_te.loc[ten.index]) == y_te[ten.index]).sum()} / {(rule.predict(X_te.loc[ten.index]) == y_te[ten.index]).sum()}")

# ------------------------------------------------------------- scores ----
print("\n== scores on the 60 test rows ==")
acc_m, acc_r = pipe.score(X_te, y_te), rule.score(X_te, y_te)
auc_m = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
auc_r = roc_auc_score(y_te, rule.predict_proba(X_te)[:, 1])
p("accuracy: model / plain rule", f"{acc_m:.3f} / {acc_r:.3f}")
p("right answers: model / plain rule (of 60)", f"{round(acc_m * 60)} / {round(acc_r * 60)}")
p("AUC: model / plain rule", f"{auc_m:.3f} / {auc_r:.3f}")
p("model predicts 'up' on how many test rows", int(pipe.predict(X_te).sum()))

# Leakage check: the same model with the scaler fitted on every row, test rows included.
sc_all = StandardScaler().fit(X)
lr_all = LogisticRegression().fit(sc_all.transform(X_tr), y_tr)
auc_leak = roc_auc_score(y_te, lr_all.predict_proba(sc_all.transform(X_te))[:, 1])
p("vol_20d mean: training rows / all rows", f"{sc.mean_[2]:.3f} / {sc_all.mean_[2]:.3f}")
p("test AUC: scaler fitted on all rows / on training rows", f"{auc_leak:.3f} / {auc_m:.3f}")

# ------------------------------------------------------ cross-validation ----
print("\n== cross-validation on the training rows, scored by AUC ==")
shuffled = KFold(5, shuffle=True, random_state=0)
ordered = TimeSeriesSplit(5, gap=GAP)
kf = cross_val_score(pipe, X_tr, y_tr, cv=shuffled, scoring="roc_auc")
ts = cross_val_score(pipe, X_tr, y_tr, cv=ordered, scoring="roc_auc")
p("KFold shuffled: fold AUCs", " ".join(f"{v:.3f}" for v in kf))
p("KFold shuffled: mean", f"{kf.mean():.3f}")
p("TimeSeriesSplit: fold AUCs", " ".join(f"{v:.3f}" for v in ts))
p("TimeSeriesSplit: mean", f"{ts.mean():.3f}")
p("test AUC of the model fitted on all training rows", f"{auc_m:.3f}")
for k, (tr, va) in enumerate(ordered.split(X_tr), 1):
    p(f"  time-ordered fold {k}: train first-last (n) | validate first-last (n)",
      f"{day(X_tr.index[tr[0]])}-{day(X_tr.index[tr[-1]])} ({len(tr)}) | {day(X_tr.index[va[0]])}-{day(X_tr.index[va[-1]])} ({len(va)})")
for k, (tr, va) in enumerate(shuffled.split(X_tr), 1):
    later = (X_tr.index[tr].max() > X_tr.index[va].min())
    p(f"  shuffled fold {k}: training rows / validation rows / trains on days after a validation day",
      f"{len(tr)} / {len(va)} / {later}")


def cv_auc(splits):
    """Mean validation AUC of the pipeline over (train, validate) index pairs."""
    out = []
    for tr, va in splits:
        m = clone(pipe).fit(X_tr.iloc[tr], y_tr.iloc[tr])
        out.append(roc_auc_score(y_tr.iloc[va], m.predict_proba(X_tr.iloc[va])[:, 1]))
    return np.mean(out)


def purge(splits, h):
    """Drop every training row within h rows of a validation row."""
    for tr, va in splits:
        near = set((va[:, None] + np.arange(-h, h + 1)).ravel())
        yield np.array([i for i in tr if i not in near]), va


# Check 1: shuffled folds without the day before and after each validation day.
kf_purged = cv_auc(purge(shuffled.split(X_tr), 1))
p("check 1: shuffled, day before and after each validation row left out: mean", f"{kf_purged:.3f}")
# Check 2: the same five validation blocks as TimeSeriesSplit, trained on all other rows,
# with five rows left out on each side of the block.
n = len(X_tr)
blocks = [(np.setdiff1d(np.arange(n), va), va) for _, va in ordered.split(X_tr)]
ts_all = cv_auc(purge(blocks, GAP))
p("check 2: time-ordered blocks, trained on all other rows (5 left out each side): mean", f"{ts_all:.3f}")
# the helper reproduces cross_val_score, so the two checks differ from it only in their rows
assert abs(cv_auc(shuffled.split(X_tr)) - kf.mean()) < 1e-12 and abs(cv_auc(ordered.split(X_tr)) - ts.mean()) < 1e-12

# ------------------------------------------------------------ grid search ----
print("\n== grid search over C, time-ordered folds, scored by AUC ==")
C_VALUES = [0.01, 0.1, 1, 10, 100]
grid = GridSearchCV(pipe, {"model__C": C_VALUES}, cv=ordered, scoring="roc_auc").fit(X_tr, y_tr)
res = pd.DataFrame(grid.cv_results_)
for _, r in res.iterrows():
    p(f"  C = {r.param_model__C}: mean / sd of validation AUC", f"{r.mean_test_score:.3f} / {r.std_test_score:.3f}")
best = grid.best_estimator_
auc_best = roc_auc_score(y_te, best.predict_proba(X_te)[:, 1])
p("chosen C / its validation AUC", f"{grid.best_params_['model__C']} / {grid.best_score_:.3f}")
p("tuned model: test AUC / accuracy / right answers of 60", f"{auc_best:.3f} / {best.score(X_te, y_te):.3f} / {round(best.score(X_te, y_te) * 60)}")
p("plain rule: test AUC / accuracy", f"{auc_r:.3f} / {acc_r:.3f}")

# ------------------------------------------------------------- inspection ----
print("\n== inspection: coef_ of the tuned model (per standard deviation of each feature) ==")
coef = best.named_steps["model"].coef_[0]
for f, c in zip(FEATURES, coef):
    p(f"  {f}", f"{c:+.3f}")
p("intercept_", f"{best.named_steps['model'].intercept_[0]:+.3f}")

# ----------------------------------------------------------------- saving ----
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "model.joblib"
    joblib.dump({"model": best, "sklearn": sklearn.__version__}, path)
    back = joblib.load(path)
    same_pred = np.array_equal(back["model"].predict_proba(X_te), best.predict_proba(X_te))
    p("saved and loaded: version stored / same predictions", f"{back['sklearn']} / {same_pred}")
    assert same_pred

# ------------------------------------------------------------------ chart ----
cs.apply()
fig, axes = plt.subplots(2, 1, figsize=(8, 4.2 * 2))
for ax, cv, scores, name, n in [(axes[0], shuffled, kf, "Shuffled folds (KFold)", 1),
                                (axes[1], ordered, ts, "Time-ordered folds (TimeSeriesSplit)", 2)]:
    for k, (tr, va) in enumerate(cv.split(X_tr), 1):
        ax.scatter(X_tr.index[tr], np.full(len(tr), k), s=60, color=cs.GREY, marker="|",
                   label="training row" if k == 1 else "_")
        ax.scatter(X_tr.index[va], np.full(len(va), k), s=60, color=cs.MAROON, marker="|",
                   label="validation row" if k == 1 else "_")
        ax.text(1.01, k, f"AUC {scores[k - 1]:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set_ylim(5.6, -0.6)                       # an empty row at the top keeps the legend off the folds
    ax.set_yticks(range(1, 6))
    ax.set_ylabel("Fold (1 to 5)")
    ax.set_xlabel("Day of the training row (2025 to 2026)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    cs.title(ax, f"{name}: the days each fold uses", n)
    ax.legend(ncols=2)
cs.save(fig, OUT / "folds.svg")
print("\nchart written to", OUT / "folds.svg")
