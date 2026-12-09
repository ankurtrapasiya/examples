# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pandas==3.1.2", "matplotlib", "backtesting==0.6.6"]
# ///
"""Numbers and charts for the post "Backtesting in Python".

One company: Costco (COST). Prices: one year of adjusted closes to 14 October 2026, the last
trading day before the post's date, downloaded once from Yahoo Finance by
examples/fetch_recent.py and kept in prices.csv next to this file, so the numbers never move.
One rule throughout: hold Costco when its 10-day average close is above its 50-day average,
hold cash otherwise. Three experiments:
  1. the rule by hand in pandas, with and without a one-day lag (look-ahead);
  2. the same rule in backtesting.py, which fills a day later (fill timing);
  3. 300 fast/slow pairs chosen on the first months and checked on the later ones (over-fitting).
Run:  uv run examples/backtesting/sma_crossover.py
"""
import itertools
import sys
from pathlib import Path

import backtesting
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("backtesting")
FAST, SLOW = 10, 50
FEE = 0.001  # 0.1% of the value of each fill


def p(label, value):
    print(f"{label:<70} {value}")


def total(r):
    return float((1 + r).prod() - 1)


day = lambda d: f"{d.day} {d:%b}"  # noqa: E731
pct = lambda x: f"{100 * x:+.2f}%"  # noqa: E731

print(f"pandas {pd.__version__}, numpy {np.__version__}, backtesting {backtesting.__version__}")

# Prices to the cent, as the post's tables show them, so a reader can redo every number.
px = pd.read_csv(Path(__file__).with_name("prices.csv"), index_col="date", parse_dates=True).round(2)
close = px["COST"]
ret = close.pct_change().fillna(0.0)            # the first day earns nothing
p("first / last close, number of days", f"{close.index[0]:%d %b %Y} / {close.index[-1]:%d %b %Y} / {len(close)}")


def signal(fast, slow):
    """1 on a day whose close puts the fast average above the slow one, else 0."""
    return (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(int)


# ------------------------------------------------ 1. by hand: the look-ahead trap ----
print("\n== 1. the rule by hand ==")
f_ma, s_ma = close.rolling(FAST).mean(), close.rolling(SLOW).mean()
sig = signal(FAST, SLOW)
p("first day the 50-day average exists", f"{s_ma.first_valid_index():%d %b %Y}")
change = sig.diff().fillna(0)
p("days the signal changes (buy / sell)", f"{int((change != 0).sum())} ({int((change > 0).sum())} / {int((change < 0).sum())})")

# Table 1: ten rows around the first buy, with the day before for the first return
first_buy = change[change > 0].index[0]
i = close.index.get_loc(first_buy)
rows = close.index[i - 5:i + 5]
p("Table 1: day before the ten rows: close", f"{day(close.index[i - 6])} {close.iloc[i - 6]:.2f}")
for d in rows:
    p(f"Table 1: {day(d)} close / 10-day / 50-day / signal / return",
      f"{close[d]:.2f} / {f_ma[d]:.2f} / {s_ma[d]:.2f} / {sig[d]} / {100 * ret[d]:+.2f}")
prev = close.index[i - 1]
p(f"{day(first_buy)}: return from the closes", f"{close[first_buy]:.2f} / {close[prev]:.2f} - 1 = {pct(close[first_buy] / close[prev] - 1)}")
ten = ret[rows]
p("ten rows: cheat / honest total", f"{pct(total(sig[rows] * ten))} / {pct(total(sig.shift(1)[rows] * ten))}")

cheat = sig * ret                       # position set on the same close: impossible
honest = sig.shift(1).fillna(0) * ret   # position set on the close before
p("year: cheat / honest total return", f"{pct(total(cheat))} / {pct(total(honest))}")
p("year: look-ahead adds (points)", f"{100 * (total(cheat) - total(honest)):+.2f}")
# the two differ only on the days the signal changes
differ = (cheat - honest).abs() > 1e-15
assert set(cheat.index[differ]) <= set(change.index[change != 0])
print("Table 2: the days the signal changes")
for d in change.index[change != 0]:
    kind = "buy" if change[d] > 0 else "sell"
    p(f"  {day(d)} {kind}: return / cheat earns / honest earns",
      f"{100 * ret[d]:+.2f} / {100 * cheat[d]:+.2f} / {100 * honest[d]:+.2f}")
# sums of the two-decimal values Table 2 shows, so a reader can add the column up
buys, sells = (100 * ret[change > 0]).round(2).sum(), (100 * ret[change < 0]).round(2).sum()
p("Table 2 columns as shown: look-ahead sum / lagged sum / difference (points)",
  f"{buys:+.2f} / {sells:+.2f} / {buys - sells:+.2f}")
p("days the honest rule holds Costco", f"{int(sig.shift(1).fillna(0).sum())} of {len(close) - 1}")

# ------------------------------------- 2. backtesting.py: the fill-timing trap ----
print("\n== 2. backtesting.py ==")


class SmaCross(Strategy):
    fast, slow = FAST, SLOW

    def init(self):
        sma = lambda s, n: pd.Series(s).rolling(n).mean()  # noqa: E731
        self.fast_ma = self.I(sma, self.data.Close, self.fast)
        self.slow_ma = self.I(sma, self.data.Close, self.slow)

    def next(self):
        if crossover(self.fast_ma, self.slow_ma):
            self.buy()
        elif crossover(self.slow_ma, self.fast_ma):
            self.position.close()


ohlc = pd.DataFrame({c: close for c in ["Open", "High", "Low", "Close"]})  # closes only
lib = {}
for fee in (0.0, FEE):
    bt = Backtest(ohlc, SmaCross, cash=1_000_000, commission=fee, exclusive_orders=True, finalize_trades=True)
    lib[fee] = bt.run()
    s = lib[fee]
    p(f"commission {fee:.1%}: return / trades / time in market",
      f"{s['Return [%]']:+.2f}% / {s['# Trades']} / {s['Exposure Time [%]']:.1f}%")
p("first buy, shares: no commission / 0.1% commission",
  f"{lib[0.0]['_trades'].Size.iloc[0]} / {lib[FEE]['_trades'].Size.iloc[0]}")
tr = lib[FEE]["_trades"]
for _, t in tr.iterrows():
    p(f"  trade: bought {day(t.EntryTime)}, sold {day(t.ExitTime)}, shares", f"{t.Size}")
first_entry = tr.EntryTime.iloc[0]
p("first buy signal / library's first fill", f"{day(first_buy)} / {day(first_entry)}")
assert close.index.get_loc(first_entry) == i + 1        # filled on the next bar
lag2 = sig.shift(2).fillna(0) * ret                       # earns from two days after the signal
p("hand version, earning from two days after the signal", pct(total(lag2)))
p("library without commission minus hand with two-day lag (points)",
  f"{lib[0.0]['Return [%]'] - 100 * total(lag2):+.2f}")
move, gap = round(100 * (total(lag2) - total(honest)), 2), round(100 * (total(cheat) - total(honest)), 2)
p("one more day of lag moves the result / look-ahead gap / ratio", f"{move:+.2f} / {gap:+.2f} / {move / gap:.2f}")

# ---------------------------------------------- 3. the sweep: the over-fitting trap ----
print("\n== 3. sweep ==")
live = close.index[SLOW:]                 # first day every pair can earn: after the 50-day warm-up
mid = live[len(live) // 2]
pick, check = live[live < mid], live[live >= mid]
p("choose on / check on", f"{day(pick[0])} {pick[0].year} to {day(pick[-1])} {pick[-1].year} ({len(pick)} days) / "
  f"{day(check[0])} to {day(check[-1])} {check[-1].year} ({len(check)} days)")
windows = range(2, 51, 2)                 # 25 windows: 2, 4, ..., 50 days


def rule_returns(fast, slow):
    """The honest rule, after 0.1% for each change of position."""
    pos = signal(fast, slow).shift(1).fillna(0)
    return pos * ret - pos.diff().abs().fillna(0) * FEE


res = pd.DataFrame([(fa, sl, total(r[pick]), total(r[check]))
                    for fa, sl in itertools.combinations(windows, 2)
                    for r in [rule_returns(fa, sl)]],
                   columns=["fast", "slow", "pick", "check"]).set_index(["fast", "slow"])
p("pairs tried", len(res))
assert len(res) == 25 * 24 // 2
bh_pick, bh_check = total(ret[pick]), total(ret[check])
p("buy and hold: choosing months / checking months", f"{pct(bh_pick)} / {pct(bh_check)}")
best = res["pick"].idxmax()
print("Table 3: top five pairs on the choosing months, then the checking months")
for k, r in res.sort_values("pick", ascending=False).head(5).iterrows():
    p(f"  fast {k[0]}, slow {k[1]}", f"{pct(r.pick)} / {pct(r.check)}")
p(f"  fast {FAST}, slow {SLOW}", f"{pct(res.loc[(FAST, SLOW), 'pick'])} / {pct(res.loc[(FAST, SLOW), 'check'])}")
rank = res["check"].rank(ascending=False)
p("best pair's rank on the checking months", f"{int(rank[best])} of {len(res)}")
p("all pairs on the checking months: median / best / worst",
  f"{pct(res.check.median())} / {pct(res.check.max())} / {pct(res.check.min())}")
p("pairs above buy and hold: choosing / checking months", f"{(res.pick > bh_pick).sum()} / {(res.check > bh_check).sum()}")
rho = res["pick"].rank().corr(res["check"].rank())   # rank correlation, without scipy
p("rank correlation, choosing against checking months", f"{rho:.2f}")
top, bottom = res.pick >= res.pick.quantile(0.9), res.pick <= res.pick.quantile(0.1)
p("median on the checking months: best tenth / worst tenth on the choosing months",
  f"{pct(res.check[top].median())} / {pct(res.check[bottom].median())}")

# ------------------------------------------------------------------- charts ----
cs.apply()
minus = lambda s: s.replace("-", "−")  # noqa: E731

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(close.index, close, color=cs.GREY, lw=1, label="Costco close")
ax.plot(close.index, f_ma, color=cs.MAROON, lw=1.4, label="10-day average")
ax.plot(close.index, s_ma, color=cs.BLUE, lw=1.4, label="50-day average")
b, s_ = change[change > 0].index, change[change < 0].index
ax.scatter(b, close[b], marker="^", s=50, color=cs.GREEN, zorder=3, label="signal turns to 1 (buy)")
ax.scatter(s_, close[s_], marker="v", s=50, color=cs.AMBER, zorder=3, label="signal turns to 0 (sell)")
cs.note(ax, f"first buy signal, {day(first_buy)}", (first_buy, close[first_buy]), (-30, 30), dot=False)
w = s_ma.first_valid_index()
cs.note(ax, f"50-day average starts, {day(w)}", (w, s_ma[w]), (-20, -40), dot=False)
ax.set_xlim(close.index[0], close.index[-1])  # no date tick past the last close
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_ylim(close.min() * 0.9, close.max() * 1.05)
ax.set_xlabel("Date")
ax.set_ylabel("Costco's price (dollars)")
cs.title(ax, "Costco's close and its two averages, with the nine signal changes")
ax.legend()
cs.save(fig, OUT / "costco-crossover.svg")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(100 * res.pick, 100 * res.check, s=22, color=cs.GREY, alpha=0.8, label="one fast/slow pair")
ax.scatter([100 * res.loc[best, "pick"]], [100 * res.loc[best, "check"]], s=70, color=cs.MAROON, zorder=3,
           label=f"best pair on the choosing months ({best[0]}, {best[1]})")
ax.scatter([100 * res.loc[(FAST, SLOW), "pick"]], [100 * res.loc[(FAST, SLOW), "check"]], s=70, color=cs.PURPLE,
           zorder=3, label=f"the post's pair ({FAST}, {SLOW})")
ax.axhline(100 * bh_check, color=cs.BLUE, lw=1, ls="--", label="buy and hold, checking months")
cs.note(ax, minus(f"{pct(res.loc[best, 'pick'])}, then {pct(res.loc[best, 'check'])}"),
        (100 * res.loc[best, "pick"], 100 * res.loc[best, "check"]), (-25, -95), dot=False)
ax.set_xlabel("Return on the choosing months, Dec to May (%)")
ax.set_ylabel("Return on the checking months, May to Oct (%)")
cs.title(ax, "300 pairs: return on the months they were chosen on, then on later months")
ax.legend()
cs.save(fig, OUT / "sweep.svg")
print("\ncharts written to", OUT)
