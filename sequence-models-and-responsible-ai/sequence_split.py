# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4", "pandas==3.0.6", "matplotlib==3.11.2", "scikit-learn==1.9.1"]
# ///
"""Numbers and charts for the post "Sequence models and responsible AI".

One company: Nvidia (NVDA). Each row is one trading day. Its features are a window of the last
three daily returns (that day, lag 1, lag 2) and its label is the next trading day's return, all
in percent to two decimals. The model is scikit-learn's LinearRegression on the window, an
autoregressive model of order 3. It is scored with a date split and with a shuffled split, each
beside the average guess on the same test rows.
Prices: one year of closes, adjusted for dividends, to 27 November 2026, the last trading day
before the post's date, downloaded once from Yahoo Finance by examples/fetch_recent.py and kept
in prices.csv next to this file, so the numbers never move.
Run:  uv run examples/sequence-models-and-responsible-ai/sequence_split.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

FEATURES = ["ret", "lag1", "lag2"]


def p(label, value):
    print(f"{label:<70} {value}")


def mse(y, pred):
    return float(((y - pred) ** 2).mean())


day = lambda d: f"{d.day} {d:%b}"

# Prices to the cent, as the post's table shows them; returns in percent to two decimals.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True)["NVDA"].round(2)
ret = ((px / px.shift(1) - 1) * 100).round(2)
rows = pd.DataFrame({"close": px, "ret": ret, "lag1": ret.shift(1), "lag2": ret.shift(2), "label": ret.shift(-1)})
data = rows.dropna()                       # every row with a full window and a label
last = rows.index[-1]                      # 27 November: a full window, no label yet
p("sklearn version", sklearn.__version__)

# ------------------------------------------------------------ the table ----
print("== Table 1: the last ten rows, the window and the label ==")
p("closes before the table (10, 11, 12 Nov), for the first returns and lags",
  " / ".join(f"{c:.2f}" for c in px.iloc[-13:-10]))
table = rows.tail(10)
for d, r in table.iterrows():
    p(f"{day(d)}: close / return / lag 1 / lag 2 / next day",
      f"{r.close:.2f} / {r.ret:+.2f} / {r.lag1:+.2f} / {r.lag2:+.2f} / {r.label:+.2f}")
d = table.index[-1]
prev = table.index[-2]
p(f"{day(d)}: close / close before / return", f"{px[d]:.2f} / {px[prev]:.2f} / {(px[d] / px[prev] - 1) * 100:+.2f}%")

# One return, four places: the label of the day before, then the window of three rows.
one = rows.index[-4]                       # 23 November
pos = rows.index.get_loc(one)
p(f"{day(one)}: its return", f"{rows.ret[one]:+.2f}")
p(f"  label of {day(rows.index[pos - 1])}", f"{rows.label.iloc[pos - 1]:+.2f}")
p(f"  return of {day(rows.index[pos])} / lag 1 of {day(rows.index[pos + 1])} / lag 2 of {day(rows.index[pos + 2])}",
  f"{rows.ret.iloc[pos]:+.2f} / {rows.lag1.iloc[pos + 1]:+.2f} / {rows.lag2.iloc[pos + 2]:+.2f}")
assert rows.label.iloc[pos - 1] == rows.ret.iloc[pos] == rows.lag1.iloc[pos + 1] == rows.lag2.iloc[pos + 2]
# the same holds on every row of the year: next row's return is this row's label
assert (data.label.iloc[:-1].values == data.ret.iloc[1:].values).all()
p("rows with a window and a label / first / last",
  f"{len(data)} / {day(data.index[0])} {data.index[0].year} / {day(data.index[-1])} {data.index[-1].year}")

# ------------------------------------------------------------ the date split ----
print("\n== date split: train on the first two thirds, test on the last third ==")
X, y = data[FEATURES], data.label
Xa, Xb, ya, yb = train_test_split(X, y, test_size=1 / 3, shuffle=False)
p("training rows / first / last", f"{len(ya)} / {ya.index[0]:%d %b %Y} / {ya.index[-1]:%d %b %Y}")
p("test rows / first / last", f"{len(yb)} / {yb.index[0]:%d %b %Y} / {yb.index[-1]:%d %b %Y}")
ar = LinearRegression().fit(Xa, ya)
b0, b = round(float(ar.intercept_), 3), np.round(ar.coef_, 3)
p("intercept / weights on return, lag 1, lag 2 (three decimals)", f"{b0:+.3f} / {b[0]:+.3f} {b[1]:+.3f} {b[2]:+.3f}")

# The prediction for the day after 27 November, by hand from the rounded weights.
w = rows.loc[last, FEATURES].astype(float).values
terms = b * w
p(f"{day(last)}: window (return, lag 1, lag 2)", f"{w[0]:+.2f} {w[1]:+.2f} {w[2]:+.2f}")
p(f"{day(last)}: weight x value, three terms", " ".join(f"{t:+.3f}" for t in terms))
p(f"{day(last)}: sum of the three terms", f"{terms.sum():+.3f}")
p(f"{day(last)}: prediction = intercept + sum", f"{b0 + terms.sum():+.3f}")
p(f"{day(last)}: the library's prediction (unrounded weights)", f"{ar.predict(rows.loc[[last], FEATURES])[0]:+.3f}")
p("average guess on the date split: mean label of the training rows", f"{ya.mean():+.3f}")

mse_ar_date, mse_avg_date = mse(yb, ar.predict(Xb)), mse(yb, ya.mean())
p("date split: MSE window model / average guess", f"{mse_ar_date:.2f} / {mse_avg_date:.2f}")
# no test row's label sits in a training row: training rows all come first
leaked_date = sum(data.index.get_loc(t) + k < len(data) and data.index[data.index.get_loc(t) + k] in ya.index
                  for t in yb.index for k in (1, 2, 3))
# the two test rows whose labels are the year's largest moves, 19 and 20 November
big = data.label.abs().nlargest(2).index
sq = (yb - ar.predict(Xb)) ** 2
p("date split: rows with the two largest labels", ", ".join(f"{day(t)} ({data.label[t]:+.2f})" for t in big))
p("date split: their share of the window model's squared misses", f"{sq[big].sum() / sq.sum():.0%}")
p("date split: MSE window model / average guess without those two rows",
  f"{mse(yb.drop(big), ar.predict(Xb.drop(big))):.2f} / {mse(yb.drop(big), ya.mean()):.2f}")
p("date split: test labels that appear as a feature of a training row", leaked_date)
assert leaked_date == 0

# ------------------------------------------------------------ the shuffled split ----
print("\n== shuffled split: train_test_split default shuffle=True, random_state=0 ==")
Xs, Xt, ys, yt = train_test_split(X, y, test_size=1 / 3, random_state=0)
p("training rows / test rows", f"{len(ys)} / {len(yt)}")
train_pos = set(data.index.get_indexer(ys.index))
in_train = lambda t: [data.index.get_loc(t) + k in train_pos for k in (1, 2, 3)]
seen = [any(in_train(t)) for t in yt.index]
p("test rows whose label is a feature of at least one training row", f"{sum(seen)} of {len(yt)} ({sum(seen) / len(yt):.0%})")
later = sum(ys.index.max() > t for t in yt.index)
p("test rows with a training row dated after them", f"{later} of {len(yt)}")
p("shuffled split: rows with the two largest labels are training rows", all(t in ys.index for t in big))
# a test row of Table 1 whose label sits in a training row, with the rows that hold it
for t in yt.index.intersection(rows.index[-10:]).sort_values():
    k = data.index.get_loc(t)
    holders = [day(data.index[k + j]) for j in (1, 2, 3) if k + j in train_pos]
    p(f"shuffled split: Table 1 test row {day(t)} (label {data.label[t]:+.2f}) sits in training rows", ", ".join(holders) or "none")
ar_s = LinearRegression().fit(Xs, ys)
mse_ar_shuf, mse_avg_shuf = mse(yt, ar_s.predict(Xt)), mse(yt, ys.mean())
p("shuffled split: MSE window model / average guess", f"{mse_ar_shuf:.2f} / {mse_avg_shuf:.2f}")
# Refit on the training rows that hold no test label at all, same 82 test rows.
test_pos = set(data.index.get_indexer(yt.index))
clean = [t for t in ys.index if not any(data.index.get_loc(t) - k in test_pos for k in (1, 2, 3))]
ar_c = LinearRegression().fit(Xs.loc[clean], ys.loc[clean])
p("shuffled split: training rows that hold no test label", f"{len(clean)} of {len(ys)}")
p("shuffled split: MSE window model trained on those rows only, same 82 test rows",
  f"{mse(yt, ar_c.predict(Xt)):.2f} (beside {mse_ar_shuf:.2f} with all {len(ys)})")
bs = np.round(ar_s.coef_, 3)
p("shuffled split: intercept / weights", f"{ar_s.intercept_:+.3f} / {bs[0]:+.3f} {bs[1]:+.3f} {bs[2]:+.3f}")

# ------------------------------------------------------------ order inside the window ----
print("\n== order: the window model with its three columns in another order ==")
perm = ["lag2", "ret", "lag1"]
ar_p = LinearRegression().fit(Xa[perm], ya)
same = np.allclose(ar_p.predict(Xb[perm]), ar.predict(Xb))
p("same predictions on every test row after reordering the columns", same)
assert same
