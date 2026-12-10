# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "The market as an environment: learners assume the rules do not change".

Two experiments from Sutton and Barto (2nd edition) where the environment changes while the agent learns.
1. Exercise 2.5 (section 2.5): the 10-armed testbed with drifting values. All ten true values start
   at 0 and each takes an independent random walk, a normal step with mean 0 and standard deviation
   0.01 added on every step. Rewards are normal with mean q*(a) and variance 1 (section 2.3).
   epsilon = 0.1, 10,000 steps, sample averages against a constant step size alpha = 0.1.
   Script choices: 2,000 runs (as the testbed of section 2.3), seed 0, ties broken at random.
2. Example 8.3 (section 8.3): the shortcut maze, a 6 x 9 grid read from Figure 8.5. Start S at
   row 5, column 3, goal G at row 0, column 8 (rows from the top, from 0). A wall on row 3 covers
   columns 1 to 8 for the first 3,000 steps and columns 1 to 7 after, which opens a shorter route
   on the right. Dyna-Q (section 8.2 box) and Dyna-Q+ (section 8.3 and its footnote: a bonus
   kappa * sqrt(tau) on planning updates, untried actions allowed in planning, leading back to the
   same state with reward 0). Script choices: reward +1 for a move into the goal, 0 otherwise,
   and the agent is put back at S (the Dyna maze's rule, Example 8.1); alpha = 0.1, epsilon = 0.1,
   gamma = 0.95 (the Dyna maze's settings); n = 50 planning steps, kappa = 0.001, 20 runs with
   seeds 0 to 19, 6,000 steps.
Run:  uv run examples/rl-for-trading-market-as-environment/nonstationary.py
"""
import sys
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("rl-for-trading-market-as-environment")


def p(label, value):
    print(f"{label:<72} {value}")


# ---------------------------------------------------------------- 1. drifting bandit (Exercise 2.5)
def drifting_bandit(alpha, runs=2000, steps=10_000, k=10, eps=0.1, seed=0):
    """alpha=None: sample averages. Returns reward and best-action flag per step (mean over runs),
    and the true values and estimates of run 0 at chosen steps."""
    act, drift = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    q = np.zeros((runs, k))                            # true values, all start at 0
    Q, N = np.zeros((runs, k)), np.zeros((runs, k))    # estimates and times taken
    rows = np.arange(runs)
    reward, best = np.zeros(steps), np.zeros(steps)
    snap = {}
    for t in range(steps):
        ties = np.where(Q == Q.max(1, keepdims=True), act.random((runs, k)), -1.0)
        a = ties.argmax(1)                                         # greedy, ties at random
        explore = act.random(runs) < eps
        a = np.where(explore, act.integers(k, size=runs), a)       # explore: any action
        r = act.normal(q[rows, a], 1.0)
        reward[t] = r.mean()
        best[t] = (q[rows, a] == q.max(1)).mean()
        N[rows, a] += 1
        step = 1 / N[rows, a] if alpha is None else alpha
        Q[rows, a] += step * (r - Q[rows, a])
        q += drift.normal(0, 0.01, (runs, k))                      # every true value takes a step
        if t + 1 in (1000, 5000, 10_000):
            snap[t + 1] = (q[0].copy(), Q[0].copy(), N[0].copy())
    return reward, best, snap, q


# ---------------------------------------------------------------- 2. shortcut maze (Example 8.3)
ROWS, COLS, START, GOAL = 6, 9, (5, 3), (0, 8)
WALL_BEFORE = {(3, c) for c in range(1, 9)}
WALL_AFTER = {(3, c) for c in range(1, 8)}
SWITCH, MAZE_STEPS = 3000, 6000
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]          # up, down, right, left
ALPHA, GAMMA, EPS, N_PLAN, KAPPA, MAZE_RUNS = 0.1, 0.95, 0.1, 50, 0.001, 20
GAP = (3, 8)                                         # the square that opens at step 3,000


def move(s, a, walls):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in walls:
        r, c = s
    return (r, c), (1 if (r, c) == GOAL else 0)


def shortest(walls):
    seen, todo = {START: 0}, deque([START])
    while todo:
        s = todo.popleft()
        for a in range(4):
            s2, _ = move(s, a, walls)
            if s2 not in seen:
                seen[s2] = seen[s] + 1
                todo.append(s2)
    return seen[GOAL]


def dyna(seed, plus):
    """Dyna-Q (plus=False) or Dyna-Q+ (plus=True) on the shortcut maze, one continuing run.
    Returns cumulative reward per step and counts used in the post."""
    act, plan = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    Q = np.zeros((ROWS, COLS, 4))
    model, seen = {}, {}                             # model[(s, a)] = (reward, next state)
    last = np.zeros((ROWS, COLS, 4))                 # step at which each pair was last tried for real
    s, total, cum = START, 0, np.zeros(MAZE_STEPS)
    gap_visits = tries_after = replays_after = 0
    for t in range(1, MAZE_STEPS + 1):
        walls = WALL_BEFORE if t <= SWITCH else WALL_AFTER
        if act.random() < EPS:
            a = int(act.integers(4))
        else:
            a = int(act.choice(np.flatnonzero(Q[s] == Q[s].max())))
        s2, r = move(s, a, walls)
        Q[s][a] += ALPHA * (r + GAMMA * Q[s2].max() - Q[s][a])
        model[(s, a)] = (r, s2)
        last[s][a] = t
        if a not in seen.setdefault(s, []):
            seen[s].append(a)
        if t > SWITCH and (s, a) == ((4, 8), 0):
            tries_after += 1
        states = list(seen)
        for _ in range(N_PLAN):
            ps = states[plan.integers(len(states))]
            if plus:
                pa = int(plan.integers(4))           # footnote: untried actions allowed
                pr, ps2 = model.get((ps, pa), (0, ps))
                pr = pr + KAPPA * np.sqrt(t - last[ps][pa])
            else:
                pa = seen[ps][plan.integers(len(seen[ps]))]
                pr, ps2 = model[(ps, pa)]
            if t > SWITCH and (ps, pa) == ((4, 8), 0):
                replays_after += 1
            Q[ps][pa] += ALPHA * (pr + GAMMA * Q[ps2].max() - Q[ps][pa])
        if t == SWITCH:
            row_at_switch = model.get(((4, 8), 0))
        total += r
        cum[t - 1] = total
        s = START if s2 == GOAL else s2
        if t > SWITCH and s == GAP:
            gap_visits += 1
    return cum, gap_visits, tries_after, replays_after, row_at_switch


def main():
    cs.apply()

    print("== 1. Drifting bandit, Exercise 2.5 ==")
    n = 100
    w_avg = 1 / n
    w = {ago: 0.1 * 0.9 ** ago for ago in (0, 1, 10, 50, 99)}
    p("weight of each reward, sample average, n = 100", f"{w_avg:.4f}")
    for ago, v in w.items():
        p(f"weight, alpha 0.1, reward {ago} rewards ago (n = 100)", f"{v:.6f}")
    p("weight left on the starting estimate, (0.9)^100", f"{0.9 ** 100:.6f}")
    assert abs(sum(0.1 * 0.9 ** (n - i) for i in range(1, n + 1)) + 0.9 ** n - 1) < 1e-12
    p("sd of the walk after 10,000 steps, 0.01 * sqrt(10000)", f"{0.01 * np.sqrt(10_000):.2f}")

    res = {}
    for name, alpha in (("sample average", None), ("alpha 0.1", 0.1)):
        res[name] = drifting_bandit(alpha)
    q_end = res["alpha 0.1"][3]
    p("sd of true values at step 10,000, all runs and actions", f"{q_end.std():.3f}")
    assert np.allclose(q_end, res["sample average"][3])   # both learners face the same drift
    for name, (rew, best, snap, _) in res.items():
        for lo, hi in ((1, 1000), (4001, 5000), (9001, 10_000)):
            p(f"{name}: steps {lo:,}-{hi:,}, mean reward", f"{rew[lo-1:hi].mean():.2f}")
            p(f"{name}: steps {lo:,}-{hi:,}, % on best action", f"{100 * best[lo-1:hi].mean():.1f}")
    # run 0: the action that is best at step 10,000
    q10 = res["alpha 0.1"][2][10_000][0]
    b = int(q10.argmax())
    p("run 0: best action at step 10,000 (1 to 10)", b + 1)
    for t in (1000, 5000, 10_000):
        qt = res["alpha 0.1"][2][t][0]
        for name in res:
            _, Qt, Nt = res[name][2][t]
            p(f"run 0, step {t:,}, {name}: true / estimate / times taken / greedy",
              f"{qt[b]:.2f} / {Qt[b]:.2f} / {int(Nt[b])} / {int(Qt.argmax()) + 1}")
        p(f"run 0, step {t:,}: best action then", int(qt.argmax()) + 1)

    # Figure 1: % on the best action, smoothed over 100 steps
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(100, 10_001, 100)
    for (name, (_, best, _, _)), col, lab in zip(res.items(), (cs.MAROON, cs.BLUE),
                                                ("sample average, step 1/n", "constant step, α = 0.1")):
        y = 100 * best.reshape(-1, 100).mean(1)
        ax.plot(x, y, color=col, label=lab)
    cs.title(ax, "Drifting values: how often each learner takes the best action")
    ax.set_xlabel("Step (mean over 100 steps)")
    ax.set_ylabel("Runs on the best action (%)")
    ax.set_xlim(0, 10_000)
    ax.set_ylim(0, 100)
    ax.legend()
    cs.save(fig, OUT / "drift.svg")

    print("\n== 2. Shortcut maze, Example 8.3 ==")
    p("shortest route before step 3,000 (steps)", shortest(WALL_BEFORE))
    p("shortest route after step 3,000 (steps)", shortest(WALL_AFTER))
    p("Dyna-Q+ bonus after 3,000 untried steps, 0.001 * sqrt(3000)", f"{KAPPA * np.sqrt(3000):.4f}")
    curves = {}
    for plus, name in ((False, "Dyna-Q"), (True, "Dyna-Q+")):
        out = [dyna(seed, plus) for seed in range(MAZE_RUNS)]
        cum = np.mean([o[0] for o in out], axis=0)
        curves[name] = cum
        p(f"{name}: mean cumulative reward at step 3,000", f"{cum[SWITCH - 1]:.1f}")
        p(f"{name}: mean goals reached in steps 1-3,000", f"{cum[SWITCH - 1]:.1f}")
        p(f"{name}: mean cumulative reward at step 6,000", f"{cum[-1]:.1f}")
        p(f"{name}: mean goals reached in steps 3,001-6,000", f"{cum[-1] - cum[SWITCH - 1]:.1f}")
        p(f"{name}: runs (of {MAZE_RUNS}) that ever stood on the gap after 3,000",
          sum(o[1] > 0 for o in out))
        p(f"{name}: runs with >= 100 visits to the gap after 3,000", sum(o[1] >= 100 for o in out))
        p(f"{name}: most visits to the gap after 3,000 in one run", max(o[1] for o in out))
        rows = [o[4] for o in out if o[4] is not None]
        p(f"{name}: runs whose model has (4,8) up at step 3,000", len(rows))
        p(f"{name}: runs whose model has no row for (4,8) up at step 3,000", MAZE_RUNS - len(rows))
        p(f"{name}: those rows (reward, next state), distinct", sorted(set(rows)))
        p(f"{name}: mean real tries of (4,8) up after 3,000", f"{np.mean([o[2] for o in out]):.1f}")
        p(f"{name}: mean planning replays of (4,8) up after 3,000", f"{np.mean([o[3] for o in out]):.1f}")

    # Figure 2: goals reached in each block of 200 steps
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(200, MAZE_STEPS + 1, 200)
    rate = {}
    for (name, cum), col in zip(curves.items(), (cs.BLUE, cs.MAROON)):
        rate[name] = np.diff(np.concatenate([[0], cum[x - 1]]))
        ax.plot(x, rate[name], color=col, marker="o", ms=3, label=name)
    for name, r in rate.items():
        p(f"{name}: goals per 200 steps, block 2,801-3,000 / block 5,801-6,000",
          f"{r[SWITCH // 200 - 1]:.1f} / {r[-1]:.1f}")
    p("goals per 200 steps on the shortest routes, 200/16 and 200/10", f"{200 / 16:.1f} / {200 / 10:.1f}")
    ax.axvline(SWITCH, color=cs.GREY, ls="--", lw=1)
    cs.note(ax, "the shortcut opens", (SWITCH, 3), (40, 0), dot=False)
    cs.title(ax, "Shortcut maze: goals reached in each 200 steps")
    ax.set_xlabel("Time step (end of each block of 200)")
    ax.set_ylabel("Goals per 200 steps (mean of 20 runs)")
    ax.set_xlim(0, MAZE_STEPS + 100)
    ax.set_ylim(0, max(r.max() for r in rate.values()) * 1.1)
    ax.legend()
    cs.save(fig, OUT / "shortcut.svg")

    # The reading map beside the text: the shortcut maze with its row and column numbers, the gap
    # hatched. Each square's fill has the gid cell-r-c, so the page can outline the square a "(r, c)"
    # in the text names. No title: the page labels it.
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for r in range(ROWS):
        for c in range(COLS):
            x, y = c, ROWS - r - 1
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=cs.GREY, alpha=0.6 if (r, c) in WALL_AFTER else 0.25 if (r, c) == GAP else 0,
                                       edgecolor="none", gid=f"cell-{r}-{c}"))
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="none", edgecolor=cs.GREY, lw=0.6,
                                       hatch="////" if (r, c) == GAP else None))
    for (r, c), tag in ((START, "S"), (GOAL, "G")):
        ax.text(c + 0.5, ROWS - r - 0.5, tag, ha="center", va="center", fontsize=17, fontweight="bold")
    for r in range(ROWS):
        ax.text(-0.2, ROWS - r - 0.5, str(r), ha="right", va="center", fontsize=16)
    for c in range(COLS):
        ax.text(c + 0.5, ROWS + 0.15, str(c), ha="center", va="bottom", fontsize=16)
    ax.set_xlim(-0.8, COLS + 0.05)
    ax.set_ylim(-0.05, ROWS + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    cs.save(fig, OUT / "map.svg")


if __name__ == "__main__":
    main()
