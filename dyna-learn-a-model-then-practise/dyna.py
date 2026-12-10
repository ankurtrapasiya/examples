# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "Dyna: learn a model of the world, then practise in it".

The Dyna maze, Example 8.1 of Sutton and Barto (2nd edition, section 8.2): a 6 x 9 grid with 7
blocked cells, start S at row 2, column 0, goal G at row 0, column 8 (rows counted from the top,
from 0). Four moves; a move into a blocked cell or the edge leaves the agent where it is. Reward 0
on every move except a move into the goal, which pays +1 and ends the episode. Tabular Dyna-Q as
in the book's algorithm box, with the book's settings for the example: gamma = 0.95, alpha = 0.1,
epsilon = 0.1, action values start at 0, ties broken at random, 30 runs, n = 0, 5 and 50 planning
steps per real step, the same seed for every n. This script's own choices: numpy's generator with
seeds 0 to 29; one generator for acting and a second one for planning, so that the first episode
is the same for every n (the book reports the same); 50 episodes per run.
Run:  uv run examples/dyna-learn-a-model-then-practise/dyna.py
"""
import sys
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("dyna-learn-a-model-then-practise")
ROWS, COLS = 6, 9
START, GOAL = (2, 0), (0, 8)
WALLS = {(1, 2), (2, 2), (3, 2), (0, 7), (1, 7), (2, 7), (4, 5)}
MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]          # up, down, right, left
NAMES = ["up", "down", "right", "left"]
ALPHA, GAMMA, EPS = 0.1, 0.95, 0.1
NS, RUNS, EPISODES = (0, 5, 50), 30, 50


def p(label, value):
    print(f"{label:<70} {value}")


def step(s, a):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in WALLS:
        r, c = s                                    # blocked: stay where it is
    return (r, c), (1 if (r, c) == GOAL else 0)


def dyna_q(n, seed, episodes=EPISODES, stop=None, log=None):
    """Tabular Dyna-Q, steps (a) to (f) of the book's box. Returns Q and the steps of each episode.
    stop = (episode, step): return early, after that many real steps of that episode (both from 1)."""
    act, plan = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    Q = np.zeros((ROWS, COLS, 4))
    model, seen = {}, {}                            # model[(s, a)] = (reward, next state); seen[s] = actions taken in s
    lengths = []
    for ep in range(1, episodes + 1):
        s, t = START, 0
        while s != GOAL:
            if stop == (ep, t):
                return Q, lengths, s
            # (b) epsilon-greedy, ties broken at random
            a = int(act.integers(4)) if act.random() < EPS else int(act.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r = step(s, a)                      # (c) one real step
            old = Q[s][a]
            Q[s][a] += ALPHA * (r + GAMMA * Q[s2].max() - Q[s][a])   # (d) direct RL: the Q-learning update
            if log is not None:
                log.append(("real", ep, s, a, r, s2, old, Q[s2].max(), Q[s][a]))
            model[(s, a)] = (r, s2)                 # (e) model-learning: keep the last outcome
            seen.setdefault(s, [])
            if a not in seen[s]:
                seen[s].append(a)
            states = list(seen)
            for _ in range(n):                      # (f) planning: n updates on remembered steps
                ps = states[plan.integers(len(states))]
                pa = seen[ps][plan.integers(len(seen[ps]))]
                pr, ps2 = model[(ps, pa)]
                old = Q[ps][pa]
                Q[ps][pa] += ALPHA * (pr + GAMMA * Q[ps2].max() - Q[ps][pa])
                if log is not None:
                    log.append(("plan", ep, ps, pa, pr, ps2, old, Q[ps2].max(), Q[ps][pa]))
            s, t = s2, t + 1
        lengths.append(t)
    return Q, lengths, s


def shortest():
    # breadth-first search from S: the fewest moves to G
    dist, q = {START: 0}, deque([START])
    while q:
        s = q.popleft()
        for a in range(4):
            s2, _ = step(s, a)
            if s2 not in dist:
                dist[s2] = dist[s] + 1
                q.append(s2)
    return dist[GOAL]


cs.apply()

# ------------------------------------------------------------ the maze ----
print("== the Dyna maze ==")
p("cells / blocked / states", f"{ROWS * COLS} / {len(WALLS)} / {ROWS * COLS - len(WALLS)}")
assert ROWS * COLS - len(WALLS) == 47              # "each of the 47 states", Example 8.1
p("fewest moves from S to G", shortest())
assert shortest() == 14                            # the floor of the book's Figure 8.2

# ------------------------------------------------------------ run 0, by hand ----
print("\n== seed 0, n = 50: the first real steps and the model ==")
log = []
dyna_q(50, 0, episodes=2, log=log)
real = [u for u in log if u[0] == "real"]
for i, (_, ep, s, a, r, s2, old, nx, new) in enumerate(real[:6], 1):
    p(f"real step {i}: state / action / reward / next state", f"{s} / {NAMES[a]} / {r} / {s2}")
ep1 = [u for u in log if u[1] == 1]
first_r = next(i for i, u in enumerate(ep1) if u[0] == "real" and u[4] == 1)
_, _, s, a, r, s2, old, nx, new = ep1[first_r]
p("episode 1: real steps", sum(u[0] == "real" for u in ep1))
p("last real step of episode 1: state / action / reward / next", f"{s} / {NAMES[a]} / {r} / {s2}")
p("   old Q / max Q(next) / target / TD error / new Q", f"{old} / {nx} / {r + GAMMA * nx:.4f} / {r + GAMMA * nx - old:.4f} / {new:.4f}")
assert abs(new - (old + ALPHA * (r + GAMMA * nx - old))) < 1e-12
before = [u for u in ep1[:first_r] if u[0] == "real"]
p("Q values not 0 before that step (any n): all updates gave target 0", sum(u[8] != 0 for u in ep1[:first_r]))
p("model pairs at that moment (pairs tried in episode 1)", len({(u[2], u[3]) for u in ep1 if u[0] == "real"}))
plans = ep1[first_r + 1:]
assert all(u[0] == "plan" for u in plans) and len(plans) == 50
p("planning updates after it / with a target that is not 0", f"{len(plans)} / {sum(u[4] + GAMMA * u[7] != 0 for u in plans)}")
after = log[log.index(ep1[first_r]) + 1:]
hand = next(u for u in after if u[0] == "plan" and u[5] != GOAL and u[7] > 0)
_, ep, s, a, r, s2, old, nx, new = hand
p("first planning update into a state whose value is above 0: episode / real steps before it in that episode / state / action",
  f"{ep} / {sum(u[0] == 'real' and u[1] == ep for u in log[:log.index(hand)])} / {s} / {NAMES[a]}")
p("   model says: reward / next state", f"{r} / {s2}")
p("   old Q / max Q(next) / target / TD error / new Q", f"{old} / {nx:.4f} / {r + GAMMA * nx:.6f} / {r + GAMMA * nx - old:.6f} / {new:.6f}")
assert abs(new - (old + ALPHA * (r + GAMMA * nx - old))) < 1e-12
k = sum(u[2] == (1, 8) and u[3] == 0 for u in log[:log.index(hand)])
p("updates of (1, 8) up before it, real and planning / 1 - 0.9^k", f"{k} / {1 - 0.9 ** k:.5f}")
assert abs(nx - (1 - 0.9 ** k)) < 1e-12           # each update: Q + 0.1 (1 - Q), from 0
goal_pair = [u for u in plans if u[5] == GOAL]
p("of the 50: replays of the goal step / first one old -> new", f"{len(goal_pair)} / {goal_pair[0][6]:.4f} -> {goal_pair[0][8]:.4f}")
p("cells (state, action) above 0 after episode 1, n = 50", int((dyna_q(50, 0, episodes=1)[0] > 0).sum()))
p("cells (state, action) above 0 after episode 1, n = 0", int((dyna_q(0, 0, episodes=1)[0] > 0).sum()))

print("\n== seed 0: steps in episodes 1 to 5 (the snippet prints these) ==")
for n in (0, 50):
    p(f"n = {n}", dyna_q(n, 0, episodes=5)[1])

# ------------------------------------------------------------ 30 runs ----
print(f"\n== {RUNS} runs of {EPISODES} episodes, seeds 0 to {RUNS - 1} ==")
L = {n: np.array([dyna_q(n, sd)[1] for sd in range(RUNS)]) for n in NS}
for sd in range(RUNS):
    assert L[0][sd, 0] == L[5][sd, 0] == L[50][sd, 0]   # the first episode is the same for every n
p("episode 1, mean steps (the same for every n)", f"{L[0][:, 0].mean():.0f}")
for n in NS:
    m = L[n].mean(0)
    p(f"n = {n}: mean steps in episodes 2 / 3 / 5 / 10 / 25 / 50",
      " / ".join(f"{m[e - 1]:.1f}" for e in (2, 3, 5, 10, 25, 50)))
for n in NS:
    m = L[n].mean(0)
    p(f"n = {n}: mean steps per episode, episodes 41-50", f"{m[40:].mean():.1f}")
for n in NS:
    real_steps = L[n].sum(1).mean()
    p(f"n = {n}: real steps in 50 episodes / Q updates (real x (1 + n)), mean of runs",
      f"{real_steps:.0f} / {real_steps * (1 + n):.0f}")

# ------------------------------------------------------------ the floor under epsilon-greedy ----
def to_goal():
    # fewest moves from every open square to G, one breadth-first search per square
    out = {}
    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) in WALLS:
                continue
            dist, q = {(r, c): 0}, deque([(r, c)])
            while q:
                s = q.popleft()
                for a in range(4):
                    s2, _ = step(s, a)
                    if s2 not in dist:
                        dist[s2] = dist[s] + 1
                        q.append(s2)
            out[(r, c)] = dist[GOAL]
    return out


D = to_goal()
rng = np.random.default_rng(7)
floor = []
for _ in range(20_000):
    # the shortest-route policy, followed epsilon-greedy with epsilon = 0.1
    s, t = START, 0
    while s != GOAL:
        if rng.random() < EPS:
            a = int(rng.integers(4))
        else:
            best = [a for a in range(4) if D[step(s, a)[0]] == D[s] - 1]
            a = int(rng.choice(best))
        s, t = step(s, a)[0], t + 1
    floor.append(t)
p("shortest-route policy, epsilon-greedy 0.1: mean steps over 20,000 episodes", f"{np.mean(floor):.1f}")

# ------------------------------------------------------------ the reading map beside the text ----
# The bare maze with its row and column numbers; each open square's fill has the gid cell-r-c, so the
# page can outline the square a "(r, c)" in the text names. No title: the page labels it.
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for r in range(ROWS):
    for c in range(COLS):
        x, y = c, ROWS - r - 1
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=cs.GREY, alpha=0.6 if (r, c) in WALLS else 0,
                                   edgecolor="none", gid=f"cell-{r}-{c}"))
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="none", edgecolor=cs.GREY, lw=0.6))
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

# ------------------------------------------------------------ figure 1: halfway through episode 2 ----
print("\n== seed 0: the greedy actions halfway through episode 2 ==")
half = {}
for n in (0, 50):
    l2 = dyna_q(n, 0, episodes=2)[1][1]
    Q, _, pos = dyna_q(n, 0, stop=(2, l2 // 2))
    arrows = [(r, c) for r in range(ROWS) for c in range(COLS)
              if (r, c) not in WALLS and (r, c) != GOAL and np.ptp(Q[r, c]) > 0]
    half[n] = (Q, pos, arrows)
    p(f"n = {n}: steps in episode 2 / stopped after / agent at / states with an arrow",
      f"{l2} / {l2 // 2} / {pos} / {len(arrows)}")

fig, axes = plt.subplots(2, 1, figsize=(8, 2 * 3.9))
for k, (ax, n) in enumerate(zip(axes, (0, 50)), 1):
    Q, pos, arrows = half[n]
    ax.grid(False)
    for r in range(ROWS + 1):
        ax.plot([0, COLS], [r, r], color=cs.GREY, lw=0.6, label="_")
    for c in range(COLS + 1):
        ax.plot([c, c], [0, ROWS], color=cs.GREY, lw=0.6, label="_")
    for r, c in WALLS:
        ax.fill_between([c, c + 1], ROWS - r - 1, ROWS - r, color=cs.GREY, alpha=0.6, lw=0, label="_")
    # S and G sit in the top-left corner of their cell, so the agent's square never hides them
    ax.text(START[1] + 0.1, ROWS - START[0] - 0.1, "S", ha="left", va="top", fontsize=10, fontweight="bold")
    ax.text(GOAL[1] + 0.1, ROWS - GOAL[0] - 0.1, "G", ha="left", va="top", fontsize=10, fontweight="bold")
    for r, c in arrows:
        x, y = c + 0.5, ROWS - r - 0.5
        for a in np.flatnonzero(Q[r, c] == Q[r, c].max()):
            dr, dc = MOVES[a]
            ax.annotate("", (x + 0.33 * dc, y - 0.33 * dr), (x, y),
                        arrowprops={"arrowstyle": "-|>", "color": cs.BLUE, "lw": 1.4})
    ax.plot(pos[1] + 0.6, ROWS - pos[0] - 0.6, "s", color=cs.MAROON, ms=8, label="_")
    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlabel("Column of the maze (9 columns)")
    ax.set_ylabel("Row (6 rows)")
    cs.title(ax, f"n = {n}: a greedy action in {len(arrows)} state{'s' if len(arrows) != 1 else ''}, agent in maroon", k)
fig.suptitle("Halfway through episode 2: the greedy actions without and with planning",
             fontsize=11, fontweight="bold").set_gid("chart-title")
cs.save(fig, OUT / "halfway.svg")

# ------------------------------------------------------------ figure 2: steps per episode ----
fig, ax = plt.subplots(figsize=(8, 4.2))
ep = np.arange(2, EPISODES + 1)
for n, col in zip(NS, (cs.BLUE, cs.AMBER, cs.MAROON)):
    ax.plot(ep, L[n].mean(0)[1:], color=col, label=f"n = {n} planning steps per real step")
ax.axhline(14, color=cs.GREY, lw=1, ls="--", label="_")
ax.text(EPISODES, 13.2, "shortest route, 14 steps", ha="right", va="top", fontsize=9, color=cs.INK)
# a log scale keeps 900 steps and 15 steps readable on one axis
ax.set_yscale("log")
ax.set_yticks([10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1000"])
ax.minorticks_off()
ax.set_ylim(8, 1200)
for n, e, dxy in ((0, 25, (10, 25)), (5, 5, (14, 32)), (50, 3, (22, -26))):
    cs.note(ax, f"n = {n}, episode {e}: {L[n].mean(0)[e - 1]:.1f} steps", (e, L[n].mean(0)[e - 1]), dxy)
ax.set_xlim(1, EPISODES)
ax.set_xlabel("Episode (2 to 50)")
ax.set_ylabel("Steps to the goal (mean of 30 runs, log scale)")
cs.title(ax, "Steps per episode in the Dyna maze, 0, 5 and 50 planning steps")
ax.legend()
cs.save(fig, OUT / "steps.svg")
