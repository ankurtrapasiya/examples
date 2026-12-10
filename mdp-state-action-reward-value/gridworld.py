# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and chart for the post "MDPs: a state, an action, a reward and the value of what follows".

The 5x5 gridworld of Sutton and Barto, Example 3.5: the state values of the random policy by
iterative policy evaluation (section 4.1), checked against Figure 3.2; the Bellman equation
checked by hand at two states; one short discounted return; and the optimal values by value
iteration (section 4.4), checked against Figure 3.5.
Run:  uv run examples/mdp-state-action-reward-value/gridworld.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("mdp-state-action-reward-value")
N, GAMMA, THETA = 5, 0.9, 1e-6
A, A2, B, B2 = (0, 1), (4, 1), (0, 3), (2, 3)          # (row, column), counted from 0 at the top left
CENTRE = (2, 2)
MOVES = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
STATES = [(r, c) for r in range(N) for c in range(N)]


def p(label, value):
    print(f"{label:<66} {value}")


def name(s):
    return f"row {s[0] + 1}, column {s[1] + 1}"


def step(s, a):
    """The book's rules: next state and reward for action a in state s (every move is certain)."""
    if s == A:
        return A2, 10.0
    if s == B:
        return B2, 5.0
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if 0 <= r < N and 0 <= c < N:
        return (r, c), 0.0
    return s, -1.0                                       # off the grid: stay, reward -1


def evaluate(policy_max=False):
    """In-place sweeps of the Bellman equation (4.5), or of the optimality equation (4.10) with max."""
    V = np.zeros((N, N))
    history = [V.copy()]
    while True:
        delta = 0.0
        for s in STATES:
            v = V[s]
            backups = [rew + GAMMA * V[s2] for s2, rew in (step(s, a) for a in MOVES)]
            V[s] = max(backups) if policy_max else np.mean(backups)   # random policy: 1/4 each
            delta = max(delta, abs(v - V[s]))
        history.append(V.copy())
        if delta < THETA:
            return V, history


# The book's figures, to one decimal.
FIG_3_2 = np.array([[3.3, 8.8, 4.4, 5.3, 1.5], [1.5, 3.0, 2.3, 1.9, 0.5], [0.1, 0.7, 0.7, 0.4, -0.4],
                    [-1.0, -0.4, -0.4, -0.6, -1.2], [-1.9, -1.3, -1.2, -1.4, -2.0]])
FIG_3_5 = np.array([[22.0, 24.4, 22.0, 19.4, 17.5], [19.8, 22.0, 19.8, 17.8, 16.0],
                    [17.8, 19.8, 17.8, 16.0, 14.4], [16.0, 17.8, 16.0, 14.4, 13.0],
                    [14.4, 16.0, 14.4, 13.0, 11.7]])

# ------------------------------------------------------------ the rules ----
print("== the rules: one state, each action, next state and reward ==")
for s in (A, B, CENTRE, (4, 4)):
    for a in MOVES:
        s2, rew = step(s, a)
        p(f"{name(s)}, {a}", f"-> {name(s2)}, reward {rew:+.0f}")
p("number of states / actions in each state", f"{len(STATES)} / {len(MOVES)}")

# ------------------------------------------------------------ one return ----
print("\n== a three-step walk from A, discounted at 0.9 ==")
s, rewards = A, []
for a in ("north", "south", "north"):
    s2, rew = step(s, a)
    p(f"{name(s)}, {a}", f"-> {name(s2)}, reward {rew:+.0f}")
    rewards.append(rew)
    s = s2
G = sum(GAMMA ** k * r for k, r in enumerate(rewards))
p("return of the three rewards: 10 + 0.9 x (-1) + 0.81 x 0", f"{G:.2f}")
g3 = 0.0
for r in reversed(rewards):          # the recursion G_t = R_{t+1} + gamma * G_{t+1}, from the end
    g3 = r + GAMMA * g3
    p("  return from this step, built from the end", f"{g3:.2f}")
p("weights of the first four rewards at 0.9", " ".join(f"{GAMMA ** k:.3f}" for k in range(4)))
p("return of +1 forever at 0.9 = 1 / (1 - 0.9)", f"{1 / (1 - GAMMA):.1f}")
assert abs(G - 9.1) < 1e-12 and abs(g3 - G) < 1e-12

# ------------------------------------------------------------ the random policy ----
print("\n== state values of the random policy (iterative policy evaluation) ==")
V, hist = evaluate()
p("sweeps until no value changed by more than 0.000001", len(hist) - 1)
for r in range(N):
    p(f"row {r + 1}", " ".join(f"{v:+.1f}" for v in V[r]))
assert np.all(np.abs(V - FIG_3_2) < 0.05 + 1e-9), "values do not match Figure 3.2"
p("largest gap to Figure 3.2 (one decimal)", f"{np.abs(V - FIG_3_2).max():.4f}")
for s in (A, B, CENTRE):
    p(f"value after sweep 1 / 10 / last, {name(s)}", f"{hist[1][s]:.2f} / {hist[10][s]:.2f} / {V[s]:.2f}")
    p(f"  highest value on the way, {name(s)}", f"{max(h[s] for h in hist):.2f}")
near = next(k for k in range(len(hist)) if all(abs(h[s] - V[s]) < 0.01 for h in hist[k:] for s in (A, B, CENTRE)))
p("first sweep from which A, B and centre stay within 0.01 of the end", near)

print("\n== Bellman equation at the centre state ==")
nb = {a: step(CENTRE, a) for a in MOVES}
for a, (s2, rew) in nb.items():
    p(f"  {a}: reward {rew:+.0f}, value of {name(s2)}", f"{V[s2]:+.4f}")
total = sum(V[s2] for s2, _ in nb.values())
rounded = sum(round(V[s2], 4) for s2, _ in nb.values())
p("sum of the four neighbours' values (four decimals)", f"{rounded:.4f}")
p("0.25 x 0.9 x sum", f"{0.25 * 0.9 * rounded:.3f}")
p("value of the centre state", f"{V[CENTRE]:.3f}")
p("with the book's one-decimal values: 0.25 x 0.9 x 3.0", f"{0.25 * 0.9 * 3.0:.3f}")
assert abs(0.25 * GAMMA * total - V[CENTRE]) < 1e-3

print("\n== Bellman equation at A ==")
p("value of A' / 10 + 0.9 x value of A'", f"{V[A2]:.3f} / {10 + GAMMA * V[A2]:.3f}")
p("value of A, two decimals / 10 minus it", f"{V[A]:.2f} / {10 - V[A]:.2f}")
p("with 10 + 0.9 x (-1.345), two decimals", f"{10 + 0.9 * -1.345:.2f}")
p("value of A if the discount rate were 0: 10 + 0 x value of A'", f"{10 + 0 * V[A2]:.0f}")
p("value of B' / 5 + 0.9 x value of B' / value of B", f"{V[B2]:.3f} / {5 + GAMMA * V[B2]:.3f} / {V[B]:.3f}")
assert abs(10 + GAMMA * V[A2] - V[A]) < 1e-3

print("\n== an action value at the centre ==")
up = nb["north"][0]
p("q(centre, north) = 0 + 0.9 x value of the state above", f"0.9 x {V[up]:.4f} = {GAMMA * V[up]:.4f}")
for a, (s2, rew) in nb.items():
    p(f"  q(centre, {a})", f"{rew + GAMMA * V[s2]:+.3f}")

print("\n== corner state, row 5, column 5 ==")
corner = (4, 4)
parts = [(a, *step(corner, a)) for a in MOVES]
for a, s2, rew in parts:
    p(f"  {a}: reward {rew:+.0f}, value of {name(s2)}", f"{V[s2]:+.3f}")
p("value of the corner", f"{V[corner]:.3f}")

# ------------------------------------------------------------ the best policy ----
print("\n== optimal values (value iteration) ==")
Vs, hist_s = evaluate(policy_max=True)
p("sweeps until no value changed by more than 0.000001", len(hist_s) - 1)
for r in range(N):
    p(f"row {r + 1}", " ".join(f"{v:.1f}" for v in Vs[r]))
assert np.all(np.abs(Vs - FIG_3_5) < 0.05 + 1e-9), "values do not match Figure 3.5"
p("optimal value of A' / 10 + 0.9 x it / optimal value of A", f"{Vs[A2]:.3f} / {10 + GAMMA * Vs[A2]:.3f} / {Vs[A]:.3f}")
p("one decimal: 10 + 0.9 x 16.0", f"{10 + 0.9 * 16.0:.1f}")
p("centre: random policy / best policy", f"{V[CENTRE]:.1f} / {Vs[CENTRE]:.1f}")
assert abs(10 + GAMMA * Vs[A2] - Vs[A]) < 1e-3

# ------------------------------------------------------------ chart ----
cs.apply()
fig, ax = plt.subplots(figsize=(8, 4.2))
sweeps = np.arange(len(hist))
for s, label, colour in ((A, "state A", cs.MAROON), (B, "state B", cs.BLUE), (CENTRE, "centre state", cs.GREY)):
    ax.plot(sweeps, [h[s] for h in hist], color=colour, lw=2, label=label)
cs.note(ax, f"A settles at {V[A]:.1f}", (sweeps[-1], V[A]), (-10, 14))
cs.note(ax, f"after one sweep A is {hist[1][A]:.1f}", (1, hist[1][A]), (24, -50))
ax.set_xlabel("Sweep (one update of all 25 states)")
ax.set_ylabel("State value (expected return)")
ax.set_ylim(-0.5, 11)
cs.title(ax, "Three state values of the random policy, sweep by sweep")
ax.legend()
cs.save(fig, OUT / "sweeps.svg")


# ------------------------------------------------------------ the grid figures ----
TAGS = {A: "A", A2: "A′", B: "B", B2: "B′"}


def board(ax, V=None, ring=None, top=None, small=False):
    """The 5x5 grid, row 1 at the top. With V, each square is tinted by its value (green above 0,
    maroon below) and shows it to one decimal; `ring` outlines squares the text points at."""
    top = top or (max(abs(V).max(), 1e-9) if V is not None else 1)
    for r, c in STATES:
        x, y = c, N - 1 - r
        fill, alpha = "none", 1
        if V is not None:
            fill, alpha = (cs.GREEN if V[r, c] >= 0 else cs.MAROON), 0.08 + 0.5 * abs(V[r, c]) / top
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=fill, alpha=alpha, edgecolor="none", gid=f"cell-{r}-{c}"))
        ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor="none", edgecolor=cs.INK, lw=0.8))
        if (r, c) in TAGS:
            ax.text(x + 0.06, y + 0.94, TAGS[(r, c)], fontsize=11 if small else 12, fontweight="bold", va="top")
        if V is not None:
            ax.text(x + 0.5, y + (0.36 if small else 0.42), f"{V[r, c]:.1f}".replace("-", "−"), ha="center", va="center", fontsize=13, gid=f"val-{r}-{c}")
    for r, c in ring or []:
        ax.add_patch(plt.Rectangle((c + 0.04, N - 1 - r + 0.04), 0.92, 0.92, facecolor="none", edgecolor=cs.BLUE, lw=2.2))
    for i in range(N):                                   # row numbers on the left, column numbers on top
        ax.text(-0.15, N - 0.5 - i, str(i + 1), ha="right", va="center", fontsize=12 if small else 11)
        ax.text(i + 0.5, N + 0.12, str(i + 1), ha="center", va="bottom", fontsize=12 if small else 11)
    if not small:
        ax.text(-0.15, N + 0.12, "row /\ncolumn", ha="right", va="bottom", fontsize=9, multialignment="right")
    ax.set_xlim(-0.9, N + 0.1)
    ax.set_ylim(-0.1, N + 0.5)
    ax.set_aspect("equal")
    if not small:
        # full size: mirror on the right the room the row labels take on the left, so the grid sits centred under its
        # title; the labels' width in data units changes with the limits, so settle it in a few passes
        for _ in range(4):
            ax.figure.canvas.draw()
            left = min(t.get_window_extent().x0 for t in ax.texts)
            pad = -ax.transData.inverted().transform((left, 0))[0] + 0.05
            ax.set_xlim(-pad, N + pad)
    ax.axis("off")


def centre_of(s):
    return s[1] + 0.5, N - 1 - s[0] + 0.5


def rewards_on(ax, small=False):
    """Each reward where it belongs. A reward goes with a move, not a square: the edge pays -1 for a move into it
    (an amber border), every move from A or B pays +10 or +5 (in the square, on its jump arrow), any other move 0."""
    ax.add_patch(plt.Rectangle((0, 0), N, N, facecolor="none", edgecolor=cs.AMBER, lw=3 if small else 4, zorder=4))
    for s, s2, rew in ((A, A2, "+10"), (B, B2, "+5")):
        (x0, y0), (x1, y1) = centre_of(s), centre_of(s2)
        ax.annotate("", (x1 + 0.1, y1 + 0.15), (x0 + 0.1, y0 - 0.15),
                    arrowprops={"arrowstyle": "-|>", "color": cs.MAROON, "lw": 1.6 if small else 2, "connectionstyle": "arc3,rad=0.35"})
        ax.text(x0 + 0.46, y0 + 0.46, rew, fontsize=9 if small else 12, fontweight="bold", color=cs.MAROON, ha="right", va="top")


# Figure 1: the rules on the board
fig, ax = plt.subplots(figsize=(6, 6.0))
board(ax)
rewards_on(ax)
cx, cy = centre_of(CENTRE)
for dx, dy in ((0, 0.42), (0, -0.42), (0.42, 0), (-0.42, 0)):
    ax.annotate("", (cx + dx, cy + dy), (cx, cy), arrowprops={"arrowstyle": "-|>", "color": cs.BLUE, "lw": 1.6})
ax.text(cx, cy - 0.58, "reward 0", ha="center", va="top", fontsize=11, color=cs.BLUE)
kx, ky = centre_of((4, 4))
ax.annotate("", (kx, ky - 0.5), (kx, ky + 0.1), arrowprops={"arrowstyle": "-|>", "color": cs.AMBER, "lw": 1.6})
ax.text(N / 2, -0.25, "+10, +5: any action from A or B, and the agent jumps\namber edge: a move into it pays −1, and the agent stays\nany other move: 0",
        ha="center", va="top", fontsize=11, linespacing=1.5)
ax.set_ylim(-1.05, N + 0.5)
cs.title(ax, "The gridworld's rules: two jumps, ordinary moves and the edge")
cs.save(fig, OUT / "rules.svg")

# Figure 2: the values of the random policy on the board, the centre's four neighbours ringed
fig, ax = plt.subplots(figsize=(6, 5.3))
board(ax, V, ring=[s2 for s2, _ in nb.values()])
ax.add_patch(plt.Rectangle((CENTRE[1], N - 1 - CENTRE[0]), 1, 1, facecolor="none", edgecolor=cs.INK, lw=2.2, ls="--"))
cs.title(ax, "The value of each square under the random policy, discount rate 0.9")
cs.save(fig, OUT / "values.svg")

# The reading map (demo, branch sweep-slider): the value board on its own, shown beside the text; the page
# lights the square a sentence names.
fig, ax = plt.subplots(figsize=(3.4, 3.5))
board(ax, V, small=True)
cs.save(fig, OUT / "map.svg")
# The rules map, for the sections before values are taught: each reward where it belongs, no values.
fig, ax = plt.subplots(figsize=(3.4, 3.8))
board(ax, small=True)
rewards_on(ax, small=True)
ax.text(N / 2, -0.2, "amber edge −1 · other moves 0", ha="center", va="top", fontsize=11)
ax.set_ylim(-0.75, N + 0.5)
cs.save(fig, OUT / "map-rules.svg")
# The best policy's values, for the section on the optimal policy.
fig, ax = plt.subplots(figsize=(3.4, 3.5))
board(ax, Vs, small=True)
cs.save(fig, OUT / "map-optimal.svg")

# Figure 3: the board sweep by sweep. The SVG shows sweep 1; every sweep's 25 values ride along as JSON,
# and the page adds a slider that rewrites each square's number and tint (demo, branch sweep-slider).
TOP = max(abs(h).max() for h in hist)                    # one colour scale for every sweep
fig, ax = plt.subplots(figsize=(6, 5.3))
board(ax, hist[1], top=TOP)
cs.title(ax, "The value of each square, sweep by sweep")
path = OUT / "first-sweep.svg"
cs.save(fig, path)
frames = {"label": "Sweep", "start": 1, "top": round(float(TOP), 4), "pos": cs.css_colour(cs.GREEN), "neg": cs.css_colour(cs.MAROON),
          "cells": [f"{r}-{c}" for r, c in STATES], "frames": [[round(float(h[s]), 4) for s in STATES] for h in hist],
          # the numbers as the figures print them, so the slider and the map never round differently
          "labels": [[f"{h[s]:.1f}".replace("-", "−") for s in STATES] for h in hist]}
path.write_text(path.read_text().replace("</svg>", f'<metadata id="chart-frames">{json.dumps(frames)}</metadata></svg>', 1))
snap = (1, len(hist) - 1)
for k in snap:
    p(f"after sweep {k}: A / B / A' / bottom row from / to", f"{hist[k][A]:.1f} / {hist[k][B]:.1f} / {hist[k][A2]:.1f} / {hist[k][4].max():.1f} / {hist[k][4].min():.1f}")
