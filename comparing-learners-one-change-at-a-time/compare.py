# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and chart for the post "Comparing learners: change one thing at a time, or the result
says nothing".

Part 1: the 10-armed testbed of Sutton and Barto (2nd edition, section 2.3). Greedy and
epsilon-greedy (0.1) learners with sample-average estimates run on the same 2,000 problems with
the same seeds; the measure is the average reward over the 1,000 steps of a run (section 2.10).
Ten runs by hand, then the spread between runs and the standard error.
Part 2: a parameter study in the style of the book's Figure 2.6, for epsilon-greedy and for a
greedy learner with optimistic initial values (constant step size 0.1).
Part 3: cliff walking (Example 6.6), Sarsa and Q-learning with epsilon 0.1, the mean return over
the first 100 episodes for several step sizes alpha (the book's Figure 6.3, interim performance).
Every learner is vectorised over runs; seed 0 throughout, so a rerun prints the same numbers.
Run:  uv run examples/comparing-learners-one-change-at-a-time/compare.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("comparing-learners-one-change-at-a-time")
K, STEPS, RUNS, SEED = 10, 1000, 2000, 0


def p(label, value):
    print(f"{label:<66} {value}")


def bandit(q_true, eps, q0=0.0, alpha=None, seed=SEED):
    """Mean reward over STEPS for every run; sample averages when alpha is None."""
    rng = np.random.default_rng(seed)
    runs = len(q_true)
    Q, N = np.full((runs, K), float(q0)), np.zeros((runs, K))
    total = np.zeros(runs)
    rows = np.arange(runs)
    for _ in range(STEPS):
        # greedy action, ties broken at random; a random action with probability eps
        ties = (Q == Q.max(1, keepdims=True)) * (rng.random((runs, K)) + 1)
        a = ties.argmax(1)
        explore = rng.random(runs) < eps
        a[explore] = rng.integers(K, size=explore.sum())
        r = rng.normal(q_true[rows, a])
        N[rows, a] += 1
        step = 1 / N[rows, a] if alpha is None else alpha
        Q[rows, a] += step * (r - Q[rows, a])
        total += r
    return total / STEPS


# --- part 1: one run against many -------------------------------------------------------------
q_true = np.random.default_rng(SEED).normal(size=(RUNS, K))
greedy = bandit(q_true, 0.0)
eps01 = bandit(q_true, 0.1)
best = q_true.max(1)

print("Part 1: greedy against epsilon 0.1, same 2,000 problems, same seed")
print("first ten runs: run, best true value, greedy, eps 0.1, difference (eps - greedy), 2 dp")
g10, e10 = greedy[:10].round(2), eps01[:10].round(2)
d10 = (e10 - g10).round(2)                       # differences of the shown digits, exact
for i in range(10):
    p(f"  run {i + 1}", f"best {best[i]:+.2f}  greedy {g10[i]:+.2f}  eps {e10[i]:+.2f}  diff {d10[i]:+.2f}")
p("ten runs: runs where greedy earned more", int((d10 < 0).sum()))
p("ten runs: largest / smallest difference", f"{d10.max():+.2f} / {d10.min():+.2f}")
m10 = d10.mean()
s10 = d10.std(ddof=1)
se10 = s10 / np.sqrt(10)
p("ten runs: mean difference", f"{m10:.3f}")
p("ten runs: sum of differences", f"{d10.sum():.2f}")
p("ten runs: standard deviation of the differences (n-1)", f"{s10:.3f}")
p("ten runs: standard error = sd / sqrt(10)", f"{se10:.3f}")
p("ten runs: mean - 2 SE / mean + 2 SE", f"{m10 - 2 * se10:.3f} / {m10 + 2 * se10:.3f}")
assert abs(d10.sum() / 10 - m10) < 1e-12

d = eps01 - greedy
m, s = d.mean(), d.std(ddof=1)
se = s / np.sqrt(RUNS)
p("2,000 runs: mean greedy / mean eps 0.1", f"{greedy.mean():.3f} / {eps01.mean():.3f}")
p("2,000 runs: mean difference", f"{m:.3f}")
p("2,000 runs: share of runs where greedy earned more", f"{(d < 0).mean() * 100:.1f}%")
p("2,000 runs: standard deviation of the differences", f"{s:.3f}")
p("2,000 runs: standard error = sd / sqrt(2000)", f"{se:.4f}")
p("2,000 runs: mean - 2 SE / mean + 2 SE", f"{m - 2 * se:.3f} / {m + 2 * se:.3f}")
p("2,000 runs: mean of the best true value", f"{best.mean():.3f}")
need = (2 * round(s, 3) / round(m, 3)) ** 2
p("runs for 2 SE below the mean gap: (2 x 0.540 / 0.263)^2", f"{need:.1f}")
# how often n runs drawn from the 2,000 give an interval (mean - 2 SE) that leaves out 0
boot = np.random.default_rng(SEED + 1)
for n in (17, 30, 50):
    pick = d[boot.integers(RUNS, size=(20_000, n))]
    lo_n = pick.mean(1) - 2 * pick.std(1, ddof=1) / np.sqrt(n)
    p(f"  {n} runs drawn 20,000 times: share whose interval leaves out 0", f"{(lo_n > 0).mean() * 100:.1f}%")
# the book: greedy earns about 1 a step, the best possible is about 1.55 (section 2.3)
assert abs(best.mean() - 1.55) < 0.05 and abs(greedy.mean() - 1.0) < 0.1
assert m > 2 * se and m10 - 2 * se10 < 0 < m10 + 2 * se10

# --- part 2: parameter study --------------------------------------------------------------------
EPS_GRID = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4]
Q0_GRID = [1 / 4, 1 / 2, 1, 2, 4]
FRAC = {1 / 128: "1/128", 1 / 64: "1/64", 1 / 32: "1/32", 1 / 16: "1/16", 1 / 8: "1/8",
        1 / 4: "1/4", 1 / 2: "1/2", 1: "1", 2: "2", 4: "4"}
print("\nPart 2: parameter study, mean reward over 1,000 steps, 2,000 runs (standard error)")
eps_scores, opt_scores, eps_runs, opt_runs = [], [], [], []
for e in EPS_GRID:
    x = bandit(q_true, e)
    eps_scores.append(x.mean())
    eps_runs.append(x)
    p(f"  epsilon-greedy, epsilon {FRAC[e]}", f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(RUNS):.3f})")
for q0 in Q0_GRID:
    x = bandit(q_true, 0.0, q0=q0, alpha=0.1)
    opt_scores.append(x.mean())
    opt_runs.append(x)
    p(f"  greedy, optimistic start Q0 {FRAC[q0]}, alpha 0.1", f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(RUNS):.3f})")
ie, io = int(np.argmax(eps_scores)), int(np.argmax(opt_scores))
p("best epsilon / its score", f"{FRAC[EPS_GRID[ie]]} / {eps_scores[ie]:.3f}")
p("best Q0 / its score", f"{FRAC[Q0_GRID[io]]} / {opt_scores[io]:.3f}")
p("epsilon-greedy at 1/4 against optimistic at its best", f"{eps_scores[-1]:.3f} vs {opt_scores[io]:.3f}")
p("epsilon-greedy at its best against optimistic at 1/4", f"{eps_scores[ie]:.3f} vs {opt_scores[0]:.3f}")
# the book: each method is best at an intermediate value of its parameter (section 2.10)
assert 0 < ie < len(EPS_GRID) - 1
be, bo, e4, o4 = (round(v, 3) for v in (eps_scores[ie], opt_scores[io], eps_scores[-1], opt_scores[0]))
p("gap, both at best: optimistic - epsilon", f"{bo - be:+.3f}")
# same 2,000 problems for every setting, so a gap's standard error comes from the per-run gaps
def paired(a, b):
    g = a - b
    return f"{g.mean():+.4f} (SE {g.std(ddof=1) / np.sqrt(RUNS):.4f})"
p("paired gap: epsilon 1/16 - 1/32", paired(eps_runs[3], eps_runs[2]))
p("paired gap: optimistic Q0 1/4 - epsilon 1/16", paired(opt_runs[0], eps_runs[3]))
p("paired gap: both at best, optimistic - epsilon", paired(opt_runs[io], eps_runs[ie]))
p("gap, epsilon at 1/4, optimistic at best", f"{bo - e4:+.3f}")
p("gap, epsilon at best, optimistic at 1/4", f"{o4 - be:+.3f}")
x = bandit(q_true, EPS_GRID[ie], alpha=0.1)
p("epsilon-greedy at best epsilon with constant step 0.1 (SE)", f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(RUNS):.3f})")
p("gap, both with step 0.1: optimistic best - that", f"{bo - round(x.mean(), 3):+.3f}")
p("gap epsilon 1/16 - 1/32 / gap Q0 1/4 vs epsilon 1/16", f"{eps_scores[3] - eps_scores[2]:.3f} / {eps_scores[3] - opt_scores[0]:.3f}")

fig, ax = plt.subplots(figsize=(8, 4.4))
cs.apply()
ax.plot(EPS_GRID, eps_scores, "o-", color=cs.MAROON, label="ε-greedy, against ε")
ax.plot(Q0_GRID, opt_scores, "o-", color=cs.BLUE, label="greedy with optimistic start, against Q0")
ax.set_xscale("log", base=2)
ticks = EPS_GRID + Q0_GRID[1:]
ax.set_xticks(ticks, [FRAC[t] for t in ticks])
ax.set_xlabel("Value of the learner's setting (ε or Q0, log scale)")
ax.set_ylabel("Mean reward per step (first 1,000 steps)")
cs.note(ax, f"best ε = {FRAC[EPS_GRID[ie]]}: {eps_scores[ie]:.2f}", (EPS_GRID[ie], eps_scores[ie]), (-10, 18))
cs.note(ax, f"best Q0 = {FRAC[Q0_GRID[io]]}: {opt_scores[io]:.2f}", (Q0_GRID[io], opt_scores[io]), (-10, 18))
lo = min(eps_scores + opt_scores)
ax.set_ylim(lo - 0.05, max(eps_scores + opt_scores) + 0.1)
ax.legend()
cs.title(ax, "Parameter study on the 10-armed testbed, 2,000 runs")
cs.save(fig, OUT / "parameter-study.svg")


# --- part 3: cliff walking, two changes at once ---------------------------------------------------
ROWS, COLS = 4, 12
START, GOAL = 3 * COLS, 3 * COLS + 11
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]      # up, down, right, left
NEXT = np.zeros((ROWS * COLS, 4), dtype=int)
REW = np.full((ROWS * COLS, 4), -1.0)
for s in range(ROWS * COLS):
    r0, c0 = divmod(s, COLS)
    for a, (dr, dc) in enumerate(MOVES):
        r1, c1 = min(max(r0 + dr, 0), ROWS - 1), min(max(c0 + dc, 0), COLS - 1)
        if r1 == 3 and 0 < c1 < 11:              # the cliff: -100 and back to the start
            NEXT[s, a], REW[s, a] = START, -100.0
        else:
            NEXT[s, a] = r1 * COLS + c1
EPISODES, CLIFF_RUNS, EPS = 100, 1000, 0.1


def choose(Q, s, rng):
    q = Q[np.arange(len(s)), s]
    a = ((q == q.max(1, keepdims=True)) * (rng.random(q.shape) + 1)).argmax(1)
    explore = rng.random(len(s)) < EPS
    a[explore] = rng.integers(4, size=explore.sum())
    return a


def cliff(alpha, sarsa, runs=CLIFF_RUNS, seed=SEED):
    """Return of each of the first EPISODES episodes, for every run (undiscounted)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((runs, ROWS * COLS, 4))
    s = np.full(runs, START)
    a = choose(Q, s, rng)
    ep, ret = np.zeros(runs, dtype=int), np.zeros(runs)
    returns = np.zeros((runs, EPISODES))
    idx = np.arange(runs)
    while (ep < EPISODES).any():
        live = idx[ep < EPISODES]
        sl, al = s[live], a[live]
        s2, r = NEXT[sl, al], REW[sl, al]
        done = s2 == GOAL
        a2 = choose(Q[live], s2, rng)
        nxt = Q[live, s2, a2] if sarsa else Q[live, s2].max(1)
        target = r + np.where(done, 0.0, nxt)
        Q[live, sl, al] += alpha * (target - Q[live, sl, al])
        ret[live] += r
        fin = live[done]
        returns[fin, ep[fin]] = ret[fin]
        ep[fin] += 1
        ret[fin] = 0
        s2[done] = START
        a2[done] = choose(Q[fin], s2[done], rng)
        s[live], a[live] = s2, a2
    return returns


print("\nPart 3: cliff walking, mean return over the first 100 episodes, 1,000 runs (standard error)")
ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
score, runs_of = {}, {}
for alpha in ALPHAS:
    for name, sarsa in (("Sarsa", True), ("Q-learning", False)):
        x = cliff(alpha, sarsa).mean(1)
        score[name, alpha] = round(x.mean(), 1)
        runs_of[name, alpha] = x
        p(f"  {name}, alpha {alpha}", f"{x.mean():.2f} ({x.std(ddof=1) / np.sqrt(CLIFF_RUNS):.2f})")
print("one-decimal values used in the post:", "  ".join(f"{n} {a}: {v:.1f}" for (n, a), v in score.items()))
S1, S5, Q1, Q5 = score["Sarsa", 0.1], score["Sarsa", 0.5], score["Q-learning", 0.1], score["Q-learning", 0.5]
print("two changes at once, from the one-decimal values:")
p("Sarsa at 0.5 minus Q-learning at 0.1 (both changes)", f"{S5 - Q1:+.1f}")
p("path A: method at 0.1 (S0.1 - Q0.1) + alpha for Sarsa (S0.5 - S0.1)", f"{S1 - Q1:+.1f} + {S5 - S1:+.1f}")
p("path B: alpha for Q (Q0.5 - Q0.1) + method at 0.5 (S0.5 - Q0.5)", f"{Q5 - Q1:+.1f} + {S5 - Q5:+.1f}")
assert abs((S1 - Q1) + (S5 - S1) - (S5 - Q1)) < 1e-9 and abs((Q5 - Q1) + (S5 - Q5) - (S5 - Q1)) < 1e-9
# the book's Figure 6.3: over the first 100 episodes Sarsa does better than Q-learning at small alpha
assert score["Sarsa", 0.1] > score["Q-learning", 0.1]
# how much the method matters depends on alpha: (S0.5 - Q0.5) - (S0.1 - Q0.1), run by run
inter = (runs_of["Sarsa", 0.5] - runs_of["Q-learning", 0.5]) - (runs_of["Sarsa", 0.1] - runs_of["Q-learning", 0.1])
p("method gap at 0.5 minus method gap at 0.1 (SE)", f"{inter.mean():+.2f} ({inter.std(ddof=1) / np.sqrt(CLIFF_RUNS):.2f})")
p("method gap at each alpha (S - Q)", "  ".join(f"{a}: {score['Sarsa', a] - score['Q-learning', a]:.1f}" for a in ALPHAS))
