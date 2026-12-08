# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Numbers and charts for the post "Options: a payoff is a bent line".

Part 1 uses made-up round numbers for one well-known name (DIS at 120 dollars), so every payoff,
profit and break-even can be redone by hand: a call, a put, the writer's side, intrinsic and time
value, leverage, and four positions built by adding payoffs.
Part 2 uses the blog's five tickers. The price file has no option prices, so every premium is a
model price from the Black-Scholes-Merton formula, with the volatility of the last 21 daily log
returns, an interest rate of zero and no dividends. A premium set on a day uses only prices up
to that day.
Run:  uv run examples/options-a-payoff-is-a-bent-line/options.py
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402
import market_data as md  # noqa: E402

OUT = cs.out_dir("options-a-payoff-is-a-bent-line")
MONTH = 21                    # trading days in one option's life
T = MONTH / md.TRADING_DAYS   # the same, in years
R = 0.0                       # interest rate: an assumption (part 2 prints what 4% changes)


def p(label, value):
    print(f"{label:<76} {value}")


def call_payoff(s, k):
    return np.maximum(s - k, 0)


def put_payoff(s, k):
    return np.maximum(k - s, 0)


def row(values, fmt="{:+.2f}"):
    return " ".join(fmt.format(v) for v in values)


# ------------------------------------------------- part 1: made-up numbers ----
S0, K = 120.0, 120.0                       # DIS today, and the strike of the first call and put
C, P = 4.0, 4.0                            # their premiums
ENDS = np.array([100.0, 110.0, 120.0, 130.0, 140.0])   # DIS at expiry

print("== made-up: a call and a put on DIS, strike 120, premium 4 each ==")
p("DIS at expiry", row(ENDS, "{:.0f}"))
p("share bought at 120: profit", row(ENDS - S0))
p("call payoff max(S - 120, 0)", row(call_payoff(ENDS, K), "{:.2f}"))
p("call profit (payoff - 4)", row(call_payoff(ENDS, K) - C))
p("put payoff max(120 - S, 0)", row(put_payoff(ENDS, K), "{:.2f}"))
p("put profit (payoff - 4)", row(put_payoff(ENDS, K) - P))
p("break-even: call 120 + 4 / put 120 - 4", f"{K + C:.2f} / {K - P:.2f}")
p("DIS ends at 122: call payoff / profit if exercised / profit if not", f"{call_payoff(122, K):.2f} / {call_payoff(122, K) - C:+.2f} / {-C:+.2f}")
p("one contract of 100 shares: premium paid for the call", f"{100 * C:.0f}")
p("writer of the call: profit", row(C - call_payoff(ENDS, K)))
p("writer of the put: profit", row(P - put_payoff(ENDS, K)))
p("holder's profit + writer's profit, call, at each price", row(call_payoff(ENDS, K) - C + C - call_payoff(ENDS, K)))
p("put writer's largest loss, DIS at 0: 4 - 120", f"{P - put_payoff(0, K):+.2f}")
p("call writer's profit with DIS at 200 / 400", f"{C - call_payoff(200, K):+.2f} / {C - call_payoff(400, K):+.2f}")
assert K + C == 124 and K - P == 116

print("\n== made-up: the 120 call before expiry, at three prices of DIS today ==")
today = pd.DataFrame({"share": [110.0, 120.0, 130.0], "premium": [1.0, 4.0, 11.5]})
today["intrinsic"] = call_payoff(today.share, K)
today["time"] = today.premium - today.intrinsic
for _, t in today.iterrows():
    where = "in the money" if t.share > K else "at the money" if t.share == K else "out of the money"
    p(f"DIS {t.share:.0f}: premium = intrinsic value + time value ({where})", f"{t.premium:.2f} = {t.intrinsic:.2f} + {t.time:.2f}")
assert today.time.idxmax() == 1            # the time value is largest with the share at the strike

print("\n== made-up: leverage, 1,200 dollars in shares or in calls ==")
money = 1200.0
n_shares, n_calls = money / S0, money / C
p("1,200 buys: shares at 120 / calls at 4 / contracts of 100", f"{n_shares:.0f} / {n_calls:.0f} / {n_calls / 100:.0f}")
for end in (110.0, 120.0, 124.0, 130.0, 140.0):
    shares = n_shares * (end - S0)
    calls = n_calls * call_payoff(end, K) - money
    p(f"DIS ends at {end:.0f}: shares profit (%) / calls profit (%)",
      f"{shares:+,.0f} ({shares / money:+.1%}) / {calls:+,.0f} ({calls / money:+.1%})")

print("\n== made-up: four positions built by adding payoffs ==")
KP, PP = 110.0, 1.5                        # the put of the protective put
KC, CC = 130.0, 1.0                        # the call sold in the covered call and in the spread
# the made-up premiums agree with put-call parity at an interest rate of zero: c - p = S0 - K
assert C - P == S0 - K and 11.5 - PP == S0 - KP and CC - 11.0 == S0 - KC

pp_value = ENDS + put_payoff(ENDS, KP)
p("DIS at expiry", row(ENDS, "{:.0f}"))
p("protective put: share + put payoff (strike 110) = pair is worth", row(pp_value, "{:.0f}"))
p("protective put: profit, pair - (120 + 1.50)", row(pp_value - (S0 + PP)))
p("  lowest profit 110 - 121.50 / break-even 120 + 1.50 / beats the share below 110 - 1.50",
  f"{KP - S0 - PP:+.2f} / {S0 + PP:.2f} / {KP - PP:.2f}")
cc_value = ENDS - call_payoff(ENDS, KC)
p("covered call: share - call payoff (strike 130) = pair is worth", row(cc_value, "{:.0f}"))
p("covered call: profit, pair - (120 - 1.00)", row(cc_value - (S0 - CC)))
p("  highest profit 130 - 119 / break-even 120 - 1.00 / beats the share below 130 + 1.00",
  f"{KC - S0 + CC:+.2f} / {S0 - CC:.2f} / {KC + CC:.2f}")
st_value = call_payoff(ENDS, K) + put_payoff(ENDS, K)
p("straddle: call payoff + put payoff (strike 120)", row(st_value, "{:.0f}"))
p("straddle: profit, payoff - (4 + 4)", row(st_value - (C + P)))
p("  cost / break-evens 120 - 8 and 120 + 8", f"{C + P:.2f} / {K - C - P:.2f} and {K + C + P:.2f}")
bs_value = call_payoff(ENDS, K) - call_payoff(ENDS, KC)
p("bull call spread: 120 call payoff - 130 call payoff", row(bs_value, "{:.0f}"))
p("bull call spread: profit, payoff - (4 - 1)", row(bs_value - (C - CC)))
p("  cost / lowest profit / highest profit 10 - 3 / break-even 120 + 3",
  f"{C - CC:.2f} / {-(C - CC):+.2f} / {KC - K - (C - CC):+.2f} / {K + C - CC:.2f}")
assert np.allclose(pp_value, np.maximum(ENDS, KP)) and np.allclose(cc_value, np.minimum(ENDS, KC))


# ------------------------------------------------------- part 2: real data ----
def N(x):
    """Cumulative normal distribution."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bsm(s, k, t, sigma, r=R):
    """Black-Scholes-Merton prices of a European call and put on a share with no dividends."""
    d1 = (math.log(s / k) + (r + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    call = s * N(d1) - k * math.exp(-r * t) * N(d2)
    put = k * math.exp(-r * t) * N(-d2) - s * N(-d1)
    return call, put


print("\n== the formula against a published example (stock 42, strike 40, r 10%, volatility 20%, half a year) ==")
c_x, p_x = bsm(42, 40, 0.5, 0.20, 0.10)
p("call / put from this code (the book prints 4.76 / 0.81)", f"{c_x:.2f} / {p_x:.2f}")
assert (round(c_x, 2), round(p_x, 2)) == (4.76, 0.81)

try:
    px = md.prices()
except (OSError, KeyError) as e:
    sys.exit(f"cannot read the prices file data/prices.csv: {e}")
p("\nprices: days / first day / last day", f"{len(px):,} / {px.index[0]:%d %B %Y} / {px.index[-1]:%d %B %Y}")
logret = np.log(px / px.shift(1))
vol = logret.rolling(MONTH).std() * math.sqrt(md.TRADING_DAYS)   # last 21 daily log returns, a year

print("\n== step 1: model premiums on SPY, last day of the file ==")
spy = px["SPY"]
day = spy.index[-1]
s0, sig = spy[day], vol["SPY"][day]
k = float(round(s0))                               # a whole-dollar strike next to the price
c, q = bsm(s0, k, T, sig)
p(f"SPY adjusted close on {day:%d %B %Y} / volatility of the last {MONTH} log returns", f"{s0:.2f} / {sig:.1%} a year")
p(f"strike {k:.0f}, {MONTH} trading days, r = 0: call / put", f"{c:.2f} / {q:.2f}")
p("the same at r = 4%: call / put", "{:.2f} / {:.2f}".format(*bsm(s0, k, T, sig, 0.04)))
p("premium for one contract of 100 shares: call / put", f"{100 * c:,.0f} / {100 * q:,.0f}")
p("break-even: call strike + premium / put strike - premium", f"{k + c:.2f} / {k - q:.2f}")
p("move from the close to the break-even: call / put", f"{(k + c) / s0 - 1:+.2%} / {(k - q) / s0 - 1:+.2%}")
assert abs((c - q) - (s0 - k)) < 1e-9              # put-call parity at r = 0

print("\n== steps 2 to 5: a new 21-day option at the start of every 21-day month ==")
starts = px.index[MONTH::MONTH]
OTM = 0.05                                         # the put is 5% below the price, the sold call 5% above


def months(t):
    """One row a month: the share alone, share plus put, share minus call, and an at-the-money call."""
    rows = []
    for a, b in zip(starts[:-1], starts[1:]):
        s_a, s_b, sg = px[t][a], px[t][b], vol[t][a]          # the premium uses prices up to day a only
        kp, kc = s_a * (1 - OTM), s_a * (1 + OTM)
        put = bsm(s_a, kp, T, sg)[1]
        call = bsm(s_a, kc, T, sg)[0]
        atm = bsm(s_a, s_a, T, sg)[0]
        rows.append({"start": a, "end": b, "s0": s_a, "s1": s_b, "vol": sg, "put": put, "call": call, "atm": atm,
                     "alone": s_b / s_a - 1,
                     "protected": max(s_b, kp) / (s_a + put) - 1,       # the pair costs share + put
                     "covered": min(s_b, kc) / (s_a - call) - 1,        # the pair costs share - call
                     "atm_ret": max(s_b - s_a, 0) / atm - 1})
    return pd.DataFrame(rows).set_index("start")


m = months("SPY")
p("months / first start / last end", f"{len(m)} / {m.index[0]:%d %B %Y} / {m.end.iloc[-1]:%d %B %Y}")

print("\n== step 2: the worst month of SPY, by hand ==")
w = m.alone.idxmin()
x = m.loc[w]
p("start / end", f"{w:%d %B %Y} / {x.end:%d %B %Y}")
p("SPY at the start / at the end / return", f"{x.s0:.2f} / {x.s1:.2f} / {x.alone:+.1%}")
p("volatility on the start day / strike 5% below / model premium of the put", f"{x.vol:.1%} / {x.s0 * 0.95:.2f} / {x.put:.2f}")
p("pair costs share + put / pair is worth max(end, strike) / return", f"{x.s0 + x.put:.2f} / {max(x.s1, x.s0 * 0.95):.2f} / {x.protected:+.1%}")
p("covered call that month: premium of the call 5% above / return", f"{x.call:.2f} / {x.covered:+.1%}")

print("\n== step 3: SPY alone, with a put 5% below, with a call sold 5% above ==")


def growth(r):
    return (1 + r).prod() - 1


for col, name in (("alone", "SPY alone"), ("protected", "share plus put"), ("covered", "share minus call")):
    r_ = m[col]
    p(f"{name}: average / worst / best month / growth of 1 dollar", f"{r_.mean():+.2%} / {r_.min():+.1%} / {r_.max():+.1%} / {growth(r_):+.1%}")
p("average premium, % of the share price: put / call", f"{(m.put / m.s0).mean():.2%} / {(m.call / m.s0).mean():.2%}")
p("largest premium of the put, % of the price / month / volatility that day",
  f"{(m.put / m.s0).max():.2%} / {(m.put / m.s0).idxmax():%d %B %Y} / {m.vol[(m.put / m.s0).idxmax()]:.1%}")
p("smallest premium of the put, % of the price / month / volatility that day",
  f"{(m.put / m.s0).min():.3%} / {(m.put / m.s0).idxmin():%d %B %Y} / {m.vol[(m.put / m.s0).idxmin()]:.1%}")
p("months SPY ended below the put's strike / above the call's strike", f"{int((m.alone < -OTM).sum())} / {int((m.alone > OTM).sum())}")
no_crash = m.drop(index=w)
p("the same growth without the worst month: SPY alone / share plus put", f"{growth(no_crash.alone):+.1%} / {growth(no_crash.protected):+.1%}")
bcov = m.covered.idxmax()
p(f"best month of the covered call, from {bcov:%d %B %Y}: SPY alone / covered / call premium % of price / volatility",
  f"{m.alone[bcov]:+.1%} / {m.covered[bcov]:+.1%} / {m.call[bcov] / m.s0[bcov]:.2%} / {m.vol[bcov]:.1%}")
b = m.alone.idxmax()
p(f"best month of SPY, from {b:%d %B %Y}: alone / covered / call premium % of price / volatility",
  f"{m.alone[b]:+.1%} / {m.covered[b]:+.1%} / {m.call[b] / m.s0[b]:.2%} / {m.vol[b]:.1%}")

print("\n== step 4: an at-the-money call bought every month on SPY ==")
p("average premium, % of the share price", f"{(m.atm / m.s0).mean():.2%}")
p("months the call paid nothing (return -100%) / months it returned more than +100%", f"{int((m.atm_ret == -1).sum())} / {int((m.atm_ret > 1).sum())}")
p("months SPY rose and the call still lost money", f"{int(((m.alone > 0) & (m.atm_ret < 0)).sum())}")
bc = m.atm_ret.idxmax()
p(f"best month of the call, from {bc:%d %B %Y}: SPY / the call", f"{m.alone[bc]:+.1%} / {m.atm_ret[bc]:+.0%}")

print("\n== step 5: the same put and call on all five tickers ==")
for t in md.TICKERS:
    mt = months(t)
    p(f"{t}: average volatility / average put premium % / months below the strike",
      f"{mt.vol.mean():.1%} / {(mt.put / mt.s0).mean():.2%} / {int((mt.alone < -OTM).sum())}")
    p(f"{t}: worst month alone / with put", f"{mt.alone.min():+.1%} / {mt.protected.min():+.1%}")
    p(f"{t}: growth alone / with put / with call sold", f"{growth(mt.alone):+.1%} / {growth(mt.protected):+.1%} / {growth(mt.covered):+.1%}")
    p(f"{t}: months above the call's strike", f"{int((mt.alone > OTM).sum())}")


# ------------------------------------------------------------------ charts ----
cs.apply()
GRID = np.linspace(100, 140, 161)                  # DIS at expiry, a point every 25 cents
USD = "DIS at expiry (dollars)"
PROFIT = "Profit at expiry (dollars a share)"


def draw(name, title, lines, notes):
    """One position: its profit at expiry against the share price, with the labels the post discusses."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for y, colour, style, label in lines:
        ax.plot(GRID, y, color=colour, ls=style, label=label)
    ax.axhline(0, color=cs.GREY, lw=0.8)
    for text, xy, off in notes:
        cs.note(ax, text, xy, off)
    ax.set_xlabel(USD)
    ax.set_ylabel(PROFIT)
    ax.legend()
    cs.title(ax, title)
    cs.save(fig, OUT / f"{name}.svg")
    plt.close(fig)


# no dollar signs in chart text: a pair of them would be read as a formula, and the axes are in dollars
share = (GRID - S0, cs.GREY, "--", "One share bought at 120")
draw("call-put", "Profit at expiry of a call and a put on DIS, made-up numbers",
     [share, (call_payoff(GRID, K) - C, cs.MAROON, "-", "Call with a strike of 120, after its premium of 4"),
      (put_payoff(GRID, K) - P, cs.BLUE, "-", "Put with a strike of 120, after its premium of 4")],
     [("strike 120: both lines bend", (K, -C), (0, -40)),
      (f"call breaks even at {K + C:.0f}", (K + C, 0), (14, -4)), (f"put breaks even at {K - P:.0f}", (K - P, 0), (-14, -4))])
draw("protective-put", "Protective put: a DIS share plus a put, made-up numbers",
     [share, (np.maximum(GRID, KP) - S0 - PP, cs.MAROON, "-", "Share plus a put with a strike of 110, after its premium of 1.50")],
     [(f"strike 110: the loss stops at {S0 + PP - KP:.2f}", (KP, KP - S0 - PP), (14, -16)),
      (f"break-even {S0 + PP:.2f}", (S0 + PP, 0), (12, -26))])
draw("covered-call", "Covered call: a DIS share with a call sold, made-up numbers",
     [share, (np.minimum(GRID, KC) - S0 + CC, cs.MAROON, "-", "Share with a call sold at a strike of 130, after its premium of 1")],
     [(f"strike 130:\nthe gain stops at {KC - S0 + CC:.0f}", (KC, KC - S0 + CC), (10, -26)),
      (f"break-even {S0 - CC:.0f}", (S0 - CC, 0), (-12, 26))])
draw("straddle", "Straddle: a call plus a put on DIS with one strike, made-up numbers",
     [(call_payoff(GRID, K) + put_payoff(GRID, K) - C - P, cs.MAROON, "-", "Call plus put with a strike of 120, after their premiums of 8")],
     [(f"strike 120: a loss of {C + P:.0f}", (K, -C - P), (0, 40)),
      (f"break-even {K - C - P:.0f}", (K - C - P, 0), (-14, -20)), (f"break-even {K + C + P:.0f}", (K + C + P, 0), (14, -20))])
draw("bull-call-spread", "Bull call spread on DIS: one call bought, one sold, made-up numbers",
     [(call_payoff(GRID, K) - call_payoff(GRID, KC) - (C - CC), cs.MAROON, "-", "Call bought (strike 120), call sold (strike 130), after the net premium of 3")],
     [(f"strike 120: the loss stops at {C - CC:.0f}", (K, -(C - CC)), (-10, 26)),
      (f"strike 130:\nthe gain stops at {KC - K - (C - CC):.0f}", (KC, KC - K - (C - CC)), (10, -30)),
      (f"break-even {K + C - CC:.0f}", (K + C - CC, 0), (-14, 18))])

fig, ax = plt.subplots(figsize=(8, 3.8))
rank = np.arange(1, len(m) + 1)
for col, colour, name in (("alone", cs.GREY, "SPY alone"), ("protected", cs.MAROON, "SPY plus a put 5% below"),
                          ("covered", cs.BLUE, "SPY with a call sold 5% above")):
    ax.plot(rank, 100 * np.sort(m[col].to_numpy()), marker="o", ms=3, lw=0.8, color=colour, label=name)
ax.axhline(0, color=cs.GREY, lw=0.8)
ax.set_xlabel(f"Month, sorted from the worst to the best (of {len(m)})")
ax.set_ylabel("Return over the month (%)")
cs.note(ax, f"worst month, SPY alone: {100 * m.alone.min():.1f}%".replace("-", "−"), (1, 100 * m.alone.min()), (18, 4))
cs.note(ax, f"worst month, SPY plus put: {100 * m.protected.min():.1f}%".replace("-", "−"), (1, 100 * m.protected.min()), (12, 60))
cs.note(ax, f"best month, call sold: +{100 * m.covered.max():.1f}%", (len(m), 100 * m.covered.max()), (-40, 0))
ax.legend()
cs.title(ax, f"SPY's {len(m)} months sorted, alone and with a model-priced option")
cs.save(fig, OUT / "monthly.svg")
