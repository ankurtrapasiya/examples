# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "Reinforcement learning: learning from reward, not from labels".

The 4x4 gridworld of Sutton and Barto, Example 4.1 (section 4.1): states 1 to 14, one terminal
state in two corners (cells 0 and 15), actions up, down, right, left, a reward of -1 on every
step, no discount. One episode of the equiprobable random policy from state 2, its rewards and
the return from each step (equation 3.7); then 10,000 episodes of the same policy from state 2.
Iterative policy evaluation (the book's pseudocode, section 4.1) checks the environment against
the values of Figure 4.1. Nothing is learned here.
Run:  uv run examples/reinforcement-learning-reward-not-labels/episode.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("reinforcement-learning-reward-not-labels")
MOVES = {"up": (-1, 0), "down": (1, 0), "right": (0, 1), "left": (0, -1)}
ACTIONS = list(MOVES)
TERMINAL = (0, 15)          # the shaded corners: formally one terminal state
START, SEED, RUNS = 2, 1, 10_000


def p(label, value):
    print(f"{label:<62} {value}")


def step(s, a):
    """The environment: the next cell and the reward. A move off the grid leaves the cell unchanged."""
    r, c = divmod(s, 4)
    dr, dc = MOVES[a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < 4 and 0 <= nc < 4):
        nr, nc = r, c
    return nr * 4 + nc, -1


def episode(start, rng):
    """The equiprobable random policy: each of the four actions with probability 1/4."""
    s, rows = start, []
    while s not in TERMINAL:
        a = ACTIONS[rng.integers(4)]
        s2, rew = step(s, a)
        rows.append((s, a, rew, s2))
        s = s2
    return rows


def steps_to_exit(s):
    """Fewest moves from cell s to either shaded corner (known to us, not to the agent)."""
    r, c = divmod(s, 4)
    return min(r + c, 6 - r - c)


# --- check the environment against the book: iterative policy evaluation, Figure 4.1 --------
V = np.zeros(16)
while True:
    delta = 0.0
    for s in range(16):
        if s in TERMINAL:
            continue
        v = V[s]
        V[s] = sum(0.25 * (rew + V[s2]) for s2, rew in (step(s, a) for a in ACTIONS))
        delta = max(delta, abs(v - V[s]))
    if delta < 1e-6:
        break
BOOK = np.array([0, -14, -20, -22, -14, -18, -20, -20, -20, -20, -18, -14, -22, -20, -14, 0])
assert np.array_equal(np.round(V), BOOK), np.round(V)
p("Policy evaluation reproduces Figure 4.1 (rounded)", "yes")
p("Value of state 2 under the random policy (expected return)", f"{V[START]:.4f}")

# --- state 2: every action earns -1; only where it leads differs ------------------------------
print(f"\nState {START}: each action, its reward and where it leads")
for a in ACTIONS:
    s2, rew = step(START, a)
    p(f"  {a:<6} reward {rew}  next state {s2}", f"fewest steps from there to the end {steps_to_exit(s2)}")

# --- one episode from state 2 -----------------------------------------------------------------
ep = episode(START, np.random.default_rng(SEED))
rewards = np.array([rew for _, _, rew, _ in ep])
G = rewards[::-1].cumsum()[::-1]              # G_t = R_{t+1} + ... + R_T, equation 3.7
print(f"\nOne episode of the random policy from state {START} (seed {SEED})")
print(f"{'t':>3} {'state':>6} {'action':>7} {'reward':>7} {'next':>5} {'return G_t':>11} {'to exit before->after':>22}")
moved = []
for t, (s, a, rew, s2) in enumerate(ep):
    d0, d1 = steps_to_exit(s), steps_to_exit(s2)
    kind = "closer" if d1 < d0 else "away" if d1 > d0 else "bump"
    moved.append(kind)
    print(f"{t:>3} {s:>6} {a:>7} {rew:>7} {s2:>5} {G[t]:>11} {d0:>12} -> {d1} {kind}")
T = len(ep)
assert G[0] == rewards.sum() == -T
p("Steps in the episode, T", T)
p("Return of the episode, G_0", int(G[0]))
p("Steps that moved closer to a terminal corner", moved.count("closer"))
p("Steps that moved away", moved.count("away"))
p("Steps that bumped into the edge (state unchanged)", moved.count("bump"))
shortest = steps_to_exit(START)
p(f"Shortest episode from state {START}: return", -shortest)
# every step away needs one step back; a bump is one wasted step
assert -T == -shortest - 2 * moved.count("away") - moved.count("bump")
p("Extra steps against the shortest episode", T - shortest)

# --- 10,000 episodes of the same policy from state 2 ------------------------------------------
rng = np.random.default_rng(0)
returns = np.array([-len(episode(START, rng)) for _ in range(RUNS)])
print(f"\n{RUNS:,} episodes of the random policy from state {START}")
p("Average return", f"{returns.mean():.2f}")
assert abs(returns.mean() - BOOK[START]) < 0.6
p("Median return", f"{np.median(returns):.0f}")
p("Best (largest) return", returns.max())
p("Worst (smallest) return", returns.min())
p(f"Share of episodes with return {int(G[0])} or better", f"{(returns >= G[0]).mean():.1%}")
p(f"Share of episodes with return {-shortest} (the shortest)", f"{(returns == -shortest).mean():.1%}")

# --- chart 1: the episode drawn on the grid ---------------------------------------------------
cs.apply()


def grid(ax, size=9):
    """The 16 cells with their state numbers; the fill of each cell has the gid cell-r-c for the page's reading map."""
    for cell in range(16):
        r, c = divmod(cell, 4)
        shade = cell in TERMINAL
        ax.add_patch(plt.Rectangle((c, 3 - r), 1, 1, facecolor=cs.GREY, alpha=0.35 if shade else 0, edgecolor="none",
                                   gid=f"cell-{r}-{c}"))
        ax.add_patch(plt.Rectangle((c, 3 - r), 1, 1, facecolor="none", edgecolor=cs.INK, lw=0.8))
        ax.text(c + 0.1, 3 - r + 0.88, "end" if shade else str(cell), fontsize=size, va="top")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.axis("off")


fig, ax = plt.subplots(figsize=(5.2, 5.2))
grid(ax)
centre = lambda s: (s % 4 + 0.5, 3 - s // 4 + 0.5)  # noqa: E731
# small shifts keep the out-and-back moves (steps 0 to 3) from drawing over each other
shift = {0: (-0.15, 0), 1: (0, -0.15), 2: (0, 0.15), 3: (0, -0.15)}
for t, (s, a, _, s2) in enumerate(ep):
    (x0, y0), (x1, y1) = centre(s), centre(s2)
    if s == s2:
        ax.annotate("", (x0 + 0.1, y0 + 0.45), (x0 + 0.1, y0 + 0.1),
                    arrowprops={"arrowstyle": "-|>", "color": cs.AMBER, "lw": 1.6})
        ax.text(x0 + 0.17, y0 + 0.2, str(t), fontsize=9, color=cs.AMBER)
        continue
    dx, dy = shift.get(t, (0, 0))
    ax.annotate("", (x1 + dx, y1 + dy), (x0 + dx, y0 + dy),
                arrowprops={"arrowstyle": "-|>", "color": cs.MAROON, "lw": 1.6, "shrinkA": 6, "shrinkB": 6})
    tx, ty = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
    ax.text(tx + (0.06 if x0 == x1 else 0), ty + (0.06 if y0 == y1 else 0), str(t), fontsize=9, color=cs.MAROON)
ax.plot(*centre(START), "o", ms=7, color=cs.BLUE)
ax.text(centre(START)[0] + 0.1, centre(START)[1] + 0.1, "start", fontsize=9, color=cs.BLUE)
cs.title(ax, f"One episode from state {START}: {T} steps, return {int(G[0])}".replace("-", "−"))
cs.save(fig, OUT / "episode.svg")

# --- the reading map: the bare grid beside the text (no title; the page labels it) ------------
fig, ax = plt.subplots(figsize=(3.4, 3.4))
grid(ax, size=14)
cs.save(fig, OUT / "map.svg")

# --- chart 2: returns of 10,000 episodes ------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.arange(returns.min() - 0.5, returns.max() + 1.5, 1)
ax.hist(returns, bins=bins, color=cs.MAROON, alpha=0.85)
ax.axvline(returns.mean(), color=cs.BLUE, lw=1.2, ls="--")
counts, _ = np.histogram(returns, bins=bins)
top = counts.max()
cs.note(ax, f"average {returns.mean():.1f}".replace("-", "−"), (returns.mean(), top * 0.45), (-40, 0), dot=False)
cs.note(ax, f"the episode of Figure 1: {int(G[0])}".replace("-", "−"), (G[0], counts[np.searchsorted(bins, G[0]) - 1]), (-80, 30))
cs.note(ax, f"shortest: {-shortest}".replace("-", "−"), (-shortest, counts[-1]), (-15, 15))
ax.set_xlabel("Return of the episode (sum of the rewards)")
ax.set_ylabel("Number of episodes (of 10,000)")
ax.set_ylim(0, top * 1.25)
cs.title(ax, f"Returns of {RUNS:,} random-policy episodes from state {START}")
cs.save(fig, OUT / "returns.svg")
