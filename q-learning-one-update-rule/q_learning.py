# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "Q-learning: one update rule, repeated".

Cliff walking, Example 6.6 of Sutton and Barto (2nd edition, section 6.5): a 4 x 12 grid, start at
the bottom left, goal at the bottom right, the ten cells between them are the cliff. Every move
costs 1; a move into the cliff costs 100 and sends the agent back to the start. Undiscounted
(gamma = 1). Q-learning and Sarsa as in the book's two algorithm boxes, epsilon-greedy with
epsilon = 0.1 as in the book; the step size alpha = 0.5 is this script's choice (the example does
not state one). A move into the outer wall leaves the agent where it is and costs 1.
Run:  uv run examples/q-learning-one-update-rule/q_learning.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("q-learning-one-update-rule")
ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]          # up, down, right, left
NAMES = ["up", "down", "right", "left"]
ALPHA, EPS, EPISODES, RUNS, SEED = 0.5, 0.1, 500, 100, 0


def p(label, value):
    print(f"{label:<66} {value}")


def step(s, a):
    r = min(max(s[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s[1] + MOVES[a][1], 0), COLS - 1)
    if r == 3 and 1 <= c <= 10:                     # the cliff
        return START, -100
    return (r, c), -1


def choose(Q, s, rng):
    # epsilon-greedy; ties among the best actions are broken at random
    if rng.random() < EPS:
        return int(rng.integers(4))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))


def episode(Q, rng, sarsa=False, log=None):
    """One episode, in the order of the book's algorithm boxes (sections 6.4 and 6.5)."""
    s, total, falls = START, 0, 0
    a = choose(Q, s, rng) if sarsa else None
    while s != GOAL:
        if not sarsa:
            a = choose(Q, s, rng)                   # Q-learning chooses from the updated table
        s2, r = step(s, a)
        if sarsa:
            a2 = choose(Q, s2, rng)
            nxt = Q[s2][a2]                         # Sarsa: the value of the action it will take next
        else:
            nxt = Q[s2].max()                       # Q-learning: the value of the best next action
        old = Q[s][a]
        Q[s][a] = old + ALPHA * (r + nxt - old)
        if log is not None:
            log.append((s, a, old, r, s2, nxt, Q[s][a]))
        total += r
        falls += r == -100
        s = s2
        if sarsa:
            a = a2
    return total, falls


def greedy_path(Q):
    s, path = START, [START]
    while s != GOAL and len(path) < 100:
        s, _ = step(s, int(np.argmax(Q[s])))
        path.append(s)
    return path


def run(seed, sarsa=False, log=None):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))                   # Q(terminal, .) stays 0: the goal row is never updated
    out = np.array([episode(Q, rng, sarsa, log if i == 0 else None) for i in range(EPISODES)])
    return Q, out[:, 0], out[:, 1]


cs.apply()

# ------------------------------------------------------------ the grid ----
print("== cliff walking ==")
p("grid: rows x columns / cliff cells", f"{ROWS} x {COLS} / {sum(1 for c in range(COLS) if 1 <= c <= 10)}")
best = [(2, 0)] + [(2, c) for c in range(1, 12)] + [GOAL]
p("shortest path: 1 up + 11 right + 1 down = steps / return", f"{len(best)} / {-len(best)}")
assert len(best) == 1 + 11 + 1

# ------------------------------------------------------------ one run, updates by hand ----
log = []
Q, totals, _ = run(SEED, log=log)
print("\n== Q-learning, seed 0: updates of the first episode ==")
p("updates in the first episode / its sum of rewards", f"{len(log)} / {totals[0]}")
first = log[0]
up = next(u for u in log if u[0] == START and u[1] == 0)
later = next(u for u in log if u[3] == -1 and u[2] != 0 and u[5] != 0)
for name, (s, a, old, r, s2, nxt, new) in [("first update", first), ("first move up from the start", up), ("first with old and next not 0", later)]:
    i = log.index((s, a, old, r, s2, nxt, new)) + 1
    target = r + nxt
    p(f"{name}: update no. / cell (row, col) / action / next cell", f"{i} / {s} / {NAMES[a]} / {s2}")
    p("   old Q / reward / max next / target / TD error / new Q",
      f"{old:.4f} / {r} / {nxt:.4f} / {target:.4f} / {target - old:.4f} / {new:.4f}")
    assert abs(new - (old + ALPHA * (target - old))) < 1e-12

# ------------------------------------------------------------ after 500 episodes ----
print("\n== Q-learning, seed 0, after 500 episodes ==")
p("start row: up / down / right / left", " / ".join(f"{v:.2f}" for v in Q[START]))
p("start row, six decimals", " / ".join(f"{v:.6f}" for v in Q[START]))
p("row above start (2, 0): up / down / right / left", " / ".join(f"{v:.2f}" for v in Q[2, 0]))
p("start, up: -1 + max of row (2, 0) / TD error now", f"{-1 + Q[2, 0].max():.2f} / {-1 + Q[2, 0].max() - Q[START][0]:.6f}")
p("start, right: -100 + max of start row", f"{-100 + Q[START].max():.2f}")
for i, name in enumerate(NAMES):
    s2, r = step(START, i)
    target = r + Q[s2].max()
    p(f"start, {name}: next square / reward + best next = target / TD error",
      f"{s2} / {r} + {Q[s2].max():.2f} = {target:.2f} / {target - Q[START][i]:+.4f}")
    assert abs(target - Q[START][i]) < 0.01
qpath = greedy_path(Q)
p("greedy path: steps / cells", f"{len(qpath) - 1} / {qpath}")
# every update makes a cell negative (target <= -1, old <= 0), so a cell still at 0 was never updated
never = int(sum(1 for r in range(ROWS) for c in range(COLS) for a in range(4)
                if (r, c) != GOAL and not (r == 3 and 1 <= c <= 10) and Q[r, c, a] == 0))
p("pairs never updated (outside goal and cliff)", never)
p("state-action pairs outside goal and cliff", (ROWS * COLS - 11) * 4)
tds = [(abs(rw + Q[s2].max() - Q[r, c, a]), (r, c), NAMES[a])
       for r in range(ROWS) for c in range(COLS) for a in range(4)
       if (r, c) != GOAL and not (r == 3 and 1 <= c <= 10)
       for s2, rw in [step((r, c), a)]]
big = max(tds)
p("cells with |TD error| > 0.01 / largest |TD error|, its cell and action",
  f"{sum(d > 0.01 for d, _, _ in tds)} of {len(tds)} / {big[0]:.2f} at {big[1]} {big[2]}")
p("sum of rewards, episodes 491-500 of this run", " ".join(str(t) for t in totals[-10:]))

QS, _, _ = run(SEED, sarsa=True)
spath = greedy_path(QS)
p("Sarsa, seed 0: greedy path steps / highest row reached", f"{len(spath) - 1} / {min(r for r, _ in spath)}")
p("Sarsa greedy path cells", spath)

# ------------------------------------------------------------ 100 runs ----
print(f"\n== {RUNS} runs of {EPISODES} episodes each, seeds 0 to {RUNS - 1} ==")
rq = [run(sd) for sd in range(RUNS)]
rs = [run(sd, sarsa=True) for sd in range(RUNS)]
tq, ts = np.array([x[1] for x in rq]), np.array([x[1] for x in rs])
fq, fs = np.array([x[2] for x in rq]), np.array([x[2] for x in rs])
mq, ms = tq.mean(0), ts.mean(0)
p("mean sum of rewards per episode, episodes 101-500: Q-learning", f"{mq[100:].mean():.1f}")
p("mean sum of rewards per episode, episodes 101-500: Sarsa", f"{ms[100:].mean():.1f}")
p("share of episodes 101-500 with at least one fall: Q-learning / Sarsa",
  f"{np.mean(fq[:, 100:] > 0):.3f} / {np.mean(fs[:, 100:] > 0):.3f}")
greedy_q = sum(len(greedy_path(x[0])) - 1 == 13 for x in rq)
greedy_s = [greedy_path(x[0]) for x in rs]
p("runs whose greedy path is the 13-step edge path: Q-learning", f"{greedy_q} of {RUNS}")
p("runs whose Sarsa greedy path keeps off row 2 next to the cliff", f"{sum(all(r != 2 or c in (0, 11) for r, c in g) for g in greedy_s)} of {RUNS}")
lo = min(mq[10:].min(), ms[10:].min())
p("first ten episodes, mean sum of rewards: Q-learning / Sarsa", f"{mq[:10].mean():.1f} / {ms[:10].mean():.1f}")
p("lowest mean sum, episodes 11-500", f"{lo:.1f}")

# ------------------------------------------------------------ figure 1: the grid ----
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.grid(False)
for r in range(ROWS + 1):
    ax.plot([0, COLS], [r, r], color=cs.GREY, lw=0.6, label="_")
for c in range(COLS + 1):
    ax.plot([c, c], [0, ROWS], color=cs.GREY, lw=0.6, label="_")
ax.fill_between([1, 11], 0, 1, color=cs.GREY, alpha=0.45, label="_", lw=0)
ax.text(6, 0.5, "the cliff: −100, back to start", ha="center", va="center", fontsize=9)
ax.text(0.2, 0.22, "S", ha="center", va="center", fontsize=10, fontweight="bold")
ax.text(11.8, 0.22, "G", ha="center", va="center", fontsize=10, fontweight="bold")
xy = lambda path, d: ([c + 0.5 + d for _, c in path], [ROWS - r - 0.5 + d for r, _ in path])
ax.plot(*xy(spath, 0.06), color=cs.BLUE, lw=2.2, label=f"Sarsa's greedy path, {len(spath) - 1} steps")
ax.plot(*xy(qpath, -0.06), color=cs.MAROON, lw=2.2, label=f"Q-learning's greedy path, {len(qpath) - 1} steps")
ax.set_xlim(0, COLS)
ax.set_ylim(0, ROWS)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("Column of the grid (12 columns)")
ax.set_ylabel("Row (4 rows)")
ax.set_aspect("equal")
cs.title(ax, "Cliff walking: the path each learner takes after 500 episodes")
# the paths are labelled where they run, so no legend sits on the grid
ax.text(6, 3.62, f"Sarsa, {len(spath) - 1} steps", ha="center", va="bottom", fontsize=9, color=cs.BLUE)
ax.text(6, 1.62, f"Q-learning, {len(qpath) - 1} steps", ha="center", va="bottom", fontsize=9, color=cs.MAROON)
cs.save(fig, OUT / "paths.svg")

# ------------------------------------------------------------ the reading map beside the text ----
# The bare grid: S, G and the cliff. Each square's fill has the gid cell-r-c, so the page can outline
# the square a phrase in the text names. No title: the page labels it.
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for r in range(ROWS):
    for c in range(COLS):
        x, y = c, ROWS - r - 1
        cliff = r == 3 and 1 <= c <= 10
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=cs.GREY, alpha=0.45 if cliff else 0,
                                   edgecolor="none", gid=f"cell-{r}-{c}"))
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="none", edgecolor=cs.GREY, lw=0.6))
for (r, c), tag in ((START, "S"), (GOAL, "G")):
    ax.text(c + 0.5, ROWS - r - 0.5, tag, ha="center", va="center", fontsize=26, fontweight="bold")
ax.text(6, 0.5, "cliff", ha="center", va="center", fontsize=24)
ax.set_xlim(-0.05, COLS + 0.05)
ax.set_ylim(-0.05, ROWS + 0.05)
ax.set_aspect("equal")
ax.axis("off")
cs.save(fig, OUT / "map.svg")

# ------------------------------------------------------------ figure 2: rewards per episode ----
fig, ax = plt.subplots(figsize=(8, 4))
ep = np.arange(1, EPISODES + 1)
ax.plot(ep[10:], ms[10:], color=cs.BLUE, label="Sarsa")
ax.plot(ep[10:], mq[10:], color=cs.MAROON, label="Q-learning")
ax.set_ylim(min(-100, lo - 5), 0)
ax.set_xlim(0, EPISODES)
ax.set_xlabel("Episode (11 to 500)")
ax.set_ylabel("Return of the episode (mean of 100 runs)")
cs.title(ax, "Return per episode while learning, ε = 0.1")
ax.legend()
cs.save(fig, OUT / "rewards.svg")
