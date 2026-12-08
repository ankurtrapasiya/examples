# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Options: a payoff is a bent line".

One company: Nvidia (NVDA). Share prices: the closes as quoted (not adjusted for dividends) on
the ten trading days 9 to 20 November 2026, from one year of daily bars downloaded once from
Yahoo Finance by examples/fetch_recent.py (--ohlcv) and kept in ohlcv.csv next to this file, so
the numbers never move. prices.csv holds the adjusted closes of the same year and is read only
to print how far they are from the quoted ones.
The file holds no option prices. The strike and the expiry are the post's choices and the
premium is an assumption; the script does arithmetic on payoffs and prices no option.
Run:  uv run examples/options-a-payoff-is-a-bent-line/options.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("options-a-payoff-is-a-bent-line")


def p(label, value):
    print(f"{label:<72} {value}")


# Prices to the cent, as the post's table shows them, so a reader can redo every number.
here = Path(__file__)
quoted = pd.read_csv(here.with_name("ohlcv.csv"), index_col="date", parse_dates=True).close.round(2)
adjusted = pd.read_csv(here.with_name("prices.csv"), index_col="date", parse_dates=True).NVDA.round(2)
day = lambda d: f"{d.day} {d:%b}"

STRIKE = 160.0                        # the post's choice: a round number in the middle of the ten closes
EXPIRY = pd.Timestamp("2026-11-20")   # the post's choice: the third Friday of November 2026
PREMIUM = 5.0                         # assumed, dollars a share, for the call and for the put
CONTRACT = 100                        # shares in one standard contract

close = quoted.loc["2026-11-09":EXPIRY]     # the post's table
t = pd.DataFrame({"close": close})
t["call"] = np.maximum(t.close - STRIKE, 0).round(2)   # payoff if that close were the price at expiry
t["put"] = np.maximum(STRIKE - t.close, 0).round(2)

# ------------------------------------------------------------ the ten days ----
print("== ten quoted closes, and the payoff of a $160 call and put if that close were the price at expiry ==")
fridays = [d for d in pd.date_range("2026-11-01", "2026-11-30") if d.day_name() == "Friday"]
assert len(t) == 10 and t.index[-1] == EXPIRY and fridays[2] == EXPIRY
p("expiry / weekday / third Friday of November 2026", f"{EXPIRY:%d %B %Y} / {EXPIRY.day_name()} / {fridays[2]:%d %B}")
p("strike / closes above it / closes below it", f"{STRIKE:.0f} / {(t.close > STRIKE).sum()} / {(t.close < STRIKE).sum()}")
for d, r in t.iterrows():
    p(f"{day(d)}: close / call payoff / put payoff", f"{r.close:.2f} / {r.call:.2f} / {r.put:.2f}")
a, e = pd.Timestamp("2026-11-11"), EXPIRY    # the two rows the post reads
for d in (a, pd.Timestamp("2026-11-19"), e):   # 19 Nov is the row of the first check question
    p(f"{day(d)}: close - strike / strike - close", f"{t.close[d] - STRIKE:+.2f} / {STRIKE - t.close[d]:+.2f}")
p(f"{day(e)}: put payoff for one contract of {CONTRACT} shares", f"{t.put[e] * CONTRACT:,.0f}")
p("first close / last close / change for one share", f"{t.close.iloc[0]:.2f} / {t.close.iloc[-1]:.2f} / {t.close.iloc[-1] - t.close.iloc[0]:+.2f}")
gap = (quoted - adjusted).loc[t.index]
p("quoted close minus adjusted close on the ten days: smallest / largest", f"{gap.min():.2f} / {gap.max():.2f}")
assert ((t.call > 0) != (t.put > 0)).all()             # on every day exactly one of the two pays

# ------------------------------------------------- profit of the holder ----
print(f"\n== profit of the holder = payoff - premium, premium ASSUMED at {PREMIUM:.2f} a share ==")
t["call_profit"], t["put_profit"] = t.call - PREMIUM, t.put - PREMIUM
for d, r in t.iterrows():
    p(f"{day(d)}: close / call payoff, profit / put payoff, profit",
      f"{r.close:.2f} / {r.call:.2f} {r.call_profit:+.2f} / {r.put:.2f} {r.put_profit:+.2f}")
p("break-even: call = strike + premium / put = strike - premium", f"{STRIKE + PREMIUM:.0f} / {STRIKE - PREMIUM:.0f}")
p("lowest profit of the holder in the ten rows: call / put", f"{t.call_profit.min():+.2f} / {t.put_profit.min():+.2f}")
b = pd.Timestamp("2026-11-13")
p(f"{day(b)}: call payoff / profit if exercised / if not exercised", f"{t.call[b]:.2f} / {t.call_profit[b]:+.2f} / {-PREMIUM:+.2f}")
p(f"{day(e)}: put profit for one contract / premium for one contract", f"{t.put_profit[e] * CONTRACT:,.0f} / {PREMIUM * CONTRACT:,.0f}")
assert t.call_profit.min() == -PREMIUM and t.put_profit.min() == -PREMIUM

# --------------------------------------------------------------- the writer ----
print("\n== the writer: the holder's profit with the sign changed ==")
first = t.index[0]
p(f"{day(e)}: call writer / put writer", f"{-t.call_profit[e]:+.2f} / {-t.put_profit[e]:+.2f}")
p(f"{day(first)}: close / call payoff / call writer", f"{t.close[first]:.2f} / {t.call[first]:.2f} / {-t.call_profit[first]:+.2f}")
p("put writer if the share ends at zero: premium - strike", f"{PREMIUM - STRIKE:+.0f}")
assert ((t.call_profit + -t.call_profit) == 0).all()   # holder and writer add up to zero

# ---------------------------------------------- a share with an option ----
print("\n== a share with an option: worth at expiry, before and after the assumed premium ==")
t["floor"] = t.close + t.put             # protective put: a share and a put, both bought
t["ceiling"] = t.close - t.call          # covered call: a share bought, a call written
assert np.allclose(t.floor, np.maximum(t.close, STRIKE)) and np.allclose(t.ceiling, np.minimum(t.close, STRIKE))
for d, r in t.iterrows():
    p(f"{day(d)}: share / put payoff / share + put / call payoff / share - call",
      f"{r.close:.2f} / {r.put:.2f} / {r.floor:.2f} / {r.call:.2f} / {r.ceiling:.2f}")
for d in (a, e):
    r = t.loc[d]
    p(f"{day(d)}: share + put - premium / against the share alone", f"{r.floor - PREMIUM:.2f} / {r.floor - PREMIUM - r.close:+.2f}")
    p(f"{day(d)}: share - call + premium / against the share alone", f"{r.ceiling + PREMIUM:.2f} / {r.ceiling + PREMIUM - r.close:+.2f}")
p("share + put is ahead of the share alone below / share - call below", f"{STRIKE - PREMIUM:.0f} / {STRIKE + PREMIUM:.0f}")

# ------------------------------------------------------------------ charts ----
cs.apply()
s = np.array([115.0, STRIKE, 190.0])     # prices at expiry: a payoff line needs only its ends and its bend
up, down = t[t.call > 0], t[t.put > 0]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(s, s - STRIKE, color=cs.GREY, lw=1.3, ls="--", label="a straight line: the price minus 160")
ax.plot(s, np.maximum(s - STRIKE, 0), color=cs.MAROON, lw=2, label="payoff of the call")
ax.plot(s, np.maximum(STRIKE - s, 0), color=cs.BLUE, lw=2, label="payoff of the put")
ax.scatter(up.close, up.call, color=cs.MAROON, s=40, zorder=3, label="a close above 160: the call pays")
ax.scatter(down.close, down.put, color=cs.BLUE, s=40, zorder=3, label="a close below 160: the put pays")
cs.note(ax, f"{day(a)}: close {t.close[a]:.2f}, the call pays {t.call[a]:.2f}", (t.close[a], t.call[a]), (-14, 34), dot=False)
cs.note(ax, f"{day(e)}, the expiry: close {t.close[e]:.2f}, the put pays {t.put[e]:.2f}", (t.close[e], t.put[e]), (16, 12), dot=False)
cs.note(ax, "the bend, at the strike of 160", (STRIKE, 0), (0, -46))
ax.set_xlim(113, 192)
ax.set_ylim(-48, 48)
ax.set_xlabel("Nvidia's share price at expiry (dollars)")
ax.set_ylabel("Payoff of the option (dollars for one share)")
cs.title(ax, "Payoff at expiry of a call and a put on Nvidia, strike 160, at ten real closes")
ax.legend()
cs.save(fig, OUT / "payoff.svg")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(s, s, color=cs.GREY, lw=1.3, ls="--", label="the share alone")
ax.plot(s, np.maximum(s, STRIKE) - PREMIUM, color=cs.MAROON, lw=2, label="the share plus the put, less the premium paid")
ax.plot(s, np.minimum(s, STRIKE) + PREMIUM, color=cs.BLUE, lw=2, label="the share with the call written, plus the premium received")
lo, hi = t.loc[e], t.loc[a]              # the two rows the post reads: one below the strike, one above
cs.note(ax, f"{day(e)}, close {lo.close:.2f}:\nwith the put, {lo.floor - PREMIUM:.2f}", (lo.close, lo.floor - PREMIUM), (6, 16))
cs.note(ax, f"{day(e)}: the share alone, {lo.close:.2f}", (lo.close, lo.close), (30, -16))
cs.note(ax, f"{day(a)}, close {hi.close:.2f}:\nwith the call written, {hi.ceiling + PREMIUM:.2f}", (hi.close, hi.ceiling + PREMIUM), (-14, -78))
ax.set_xlim(113, 192)
ax.set_ylim(108, 196)
ax.set_xlabel("Nvidia's share price at expiry (dollars)")
ax.set_ylabel("Worth at expiry after the premium (dollars for one share)")
cs.title(ax, "A share with an option, strike 160: worth at expiry after an assumed premium of 5")
ax.legend()
cs.save(fig, OUT / "positions.svg")
