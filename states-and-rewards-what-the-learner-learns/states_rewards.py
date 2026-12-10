# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and charts for the post "States and rewards: what you tell the learner decides what it learns".

Three examples of Sutton and Barto (2nd edition):
- the 5x5 gridworld of Example 3.5 (a task that never ends, discount 0.9) with a constant added
  to every reward (Exercise 3.15);
- the 4x4 gridworld of Example 4.1 (episodes, no discount) with a constant added to every reward
  (Exercise 3.16);
- the short corridor with switched actions of Example 13.1, where the agent sees the same thing
  in every square.
Run:  uv run examples/states-and-rewards-what-the-learner-learns/states_rewards.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("states-and-rewards-what-the-learner-learns")
THETA = 1e-10


def p(label, value):
    print(f"{label:<70} {value}")


def evaluate(states, actions, step, gamma, best=False):
    """In-place sweeps of the Bellman equation: random policy (mean) or optimal values (max)."""
    V = {s: 0.0 for s in states}
    while True:
        delta = 0.0
        for s in states:
            backups = [r + gamma * V.get(s2, 0.0) for s2, r in (step(s, a) for a in actions)]
            v = max(backups) if best else float(np.mean(backups))
            delta, V[s] = max(delta, abs(v - V[s])), v
        if delta < THETA:
            return V


def greedy(states, actions, step, gamma, V):
    """For each state, the set of actions whose one-step result r + gamma * V(next) is largest."""
    out = {}
    for s in states:
        q = {a: step(s, a)[1] + gamma * V.get(step(s, a)[0], 0.0) for a in actions}
        out[s] = {a for a in actions if q[a] > max(q.values()) - 1e-9}
    return out


# ============================================================ 5x5 gridworld, Example 3.5 ====
N5, G5 = 5, 0.9
A, A2, B, B2 = (0, 1), (4, 1), (0, 3), (2, 3)
M5 = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
S5 = [(r, c) for r in range(N5) for c in range(N5)]


def grid5(c):
    def step(s, a):
        if s == A:
            return A2, 10.0 + c
        if s == B:
            return B2, 5.0 + c
        r, col = s[0] + M5[a][0], s[1] + M5[a][1]
        if 0 <= r < N5 and 0 <= col < N5:
            return (r, col), 0.0 + c
        return s, -1.0 + c
    return step


FIG_3_2 = np.array([[3.3, 8.8, 4.4, 5.3, 1.5], [1.5, 3.0, 2.3, 1.9, 0.5], [0.1, 0.7, 0.7, 0.4, -0.4],
                    [-1.0, -0.4, -0.4, -0.6, -1.2], [-1.9, -1.3, -1.2, -1.4, -2.0]])
FIG_3_5_A = 24.4

print("== 5x5 gridworld (Example 3.5), a task that never ends, discount 0.9 ==")
CONT = 1.0
V0 = evaluate(S5, M5, grid5(0.0), G5)
Vc = evaluate(S5, M5, grid5(CONT), G5)
assert all(abs(V0[s] - FIG_3_2[s]) < 0.05 + 1e-9 for s in S5), "values do not match Figure 3.2"
shift = [Vc[s] - V0[s] for s in S5]
p("constant added to every reward", f"{CONT:+.0f}")
p("rewards: ordinary move / edge / leaving A / leaving B", f"{0 + CONT:+.0f} / {-1 + CONT:+.0f} / {10 + CONT:+.0f} / {5 + CONT:+.0f}")
p("constant / (1 - discount)", f"{CONT / (1 - G5):.2f}")
p("smallest and largest change of a value, random policy", f"{min(shift):.6f} / {max(shift):.6f}")
assert max(abs(d - CONT / (1 - G5)) for d in shift) < 1e-6
for s, nm in ((A, "A"), (B, "B"), ((2, 2), "centre"), ((4, 4), "bottom-right corner")):
    p(f"random policy, value of {nm}: before / after / change", f"{V0[s]:.2f} / {Vc[s]:.2f} / {Vc[s] - V0[s]:.2f}")
same_rand = greedy(S5, M5, grid5(0.0), G5, V0) == greedy(S5, M5, grid5(CONT), G5, Vc)
O0 = evaluate(S5, M5, grid5(0.0), G5, best=True)
Oc = evaluate(S5, M5, grid5(CONT), G5, best=True)
assert abs(O0[A] - FIG_3_5_A) < 0.05
same_opt = greedy(S5, M5, grid5(0.0), G5, O0) == greedy(S5, M5, grid5(CONT), G5, Oc)
p("optimal value of A: before / after", f"{O0[A]:.1f} / {Oc[A]:.1f}")
p("greedy actions the same in all 25 states: random values / optimal values", f"{same_rand} / {same_opt}")
assert same_rand and same_opt

# ============================================================ 4x4 gridworld, Example 4.1 ====
print("\n== 4x4 gridworld (Example 4.1), episodes, no discount ==")
M4 = {"up": (-1, 0), "down": (1, 0), "right": (0, 1), "left": (0, -1)}
S4 = list(range(1, 15))                           # state 0 = both shaded corners = the end
END = 0


def grid4(c):
    def step(s, a):
        r, col = divmod(s, 4)
        r2, c2 = r + M4[a][0], col + M4[a][1]
        s2 = r2 * 4 + c2 if 0 <= r2 < 4 and 0 <= c2 < 4 else s
        return (END if s2 in (0, 15) else s2), -1.0 + c
    return step


FIG_4_1 = {1: -14, 2: -20, 3: -22, 4: -14, 5: -18, 6: -20, 7: -20, 8: -20, 9: -20, 10: -18,
           11: -14, 12: -22, 13: -20, 14: -14}
CS = (0.0, 1.0, 2.0)
vals, pols = {}, {}
for c in CS:
    V = evaluate(S4, M4, grid4(c), 1.0)
    vals[c], pols[c] = V, greedy(S4, M4, grid4(c), 1.0, V)
assert all(abs(vals[0.0][s] - FIG_4_1[s]) < 1e-6 for s in S4), "values do not match Figure 4.1"
steps_left = {s: -vals[0.0][s] for s in S4}       # book: v is minus the expected number of steps
for c in CS:
    assert all(abs(vals[c][s] - (c - 1) * steps_left[s]) < 1e-6 for s in S4)
for c in CS:
    print(f"-- constant {c:+.0f}: reward per step {-1 + c:+.0f}")
    p("  random policy, value of states 1 / 2 / 3", " / ".join(f"{vals[c][s]:+.0f}" for s in (1, 2, 3)))
    for a in ("left", "right"):
        s2, r = grid4(c)(1, a)
        p(f"  state 1, {a}: reward + value of next state ({'end' if s2 == END else s2})",
          f"{r:+.0f} + {vals[c].get(s2, 0.0):+.0f} = {r + vals[c].get(s2, 0.0):+.0f}")
    p("  greedy actions in state 1", sorted(pols[c][1]))
    p("  states where some greedy action reaches the end", sorted(s for s in S4 if any(grid4(c)(s, a)[0] == END for a in pols[c][s])))
p("expected steps to the end from states 1 / 2 / 3", " / ".join(f"{steps_left[s]:.0f}" for s in (1, 2, 3)))
# +1 per step: no greedy action enters the end, so an agent that follows them never finishes
assert not any(grid4(2.0)(s, a)[0] == END for s in S4 for a in pols[2.0][s])
# 0 per step: every action is greedy everywhere
assert all(pols[1.0][s] == set(M4) for s in S4)
# -1 per step: from Figure 4.1, the greedy policy is optimal; from state 1 it goes left
assert pols[0.0][1] == {"left"}
s, path = 1, [1]
for _ in range(6):
    s = grid4(2.0)(s, sorted(pols[2.0][s])[0])[0]
    path.append(s)
p("+1 per step, following the first greedy action from state 1", " -> ".join(map(str, path)))

# ============================================================ short corridor, Example 13.1 ====
print("\n== short corridor with switched actions (Example 13.1), reward -1 per step ==")


def corridor_value(pr):
    """Start-state value when the agent goes right with probability pr in every square (linear solve)."""
    # squares 0, 1, 2 then the goal; left in square 0 stays; in square 1 the actions are switched
    Pm = np.array([[1 - pr, pr, 0.0], [pr, 0.0, 1 - pr], [0.0, 1 - pr, 0.0]])
    return np.linalg.solve(np.eye(3) - Pm, -np.ones(3))[0]


p("square sees: right, left, right (the agent knows its square)", "3 steps, value -3")
for pr, nm in ((0.95, "epsilon-greedy right (0.1): right with probability 0.95"),
               (0.05, "epsilon-greedy left (0.1): right with probability 0.05"),
               (0.5, "right with probability 0.5")):
    p(f"value of the start, {nm}", f"{corridor_value(pr):.1f}")
grid = np.linspace(0.01, 0.99, 9801)
values = np.array([corridor_value(x) for x in grid])
best = grid[values.argmax()]
p("best probability of right / value of the start there", f"{best:.3f} / {values.max():.3f}")
p("same, rounded as in the book", f"{best:.2f} / {values.max():.1f}")
p("expected steps at the best probability", f"{-values.max():.2f}")
p("value of the start, right with probability exactly 0.59", f"{corridor_value(0.59):.2f}")
assert abs(best - 0.59) < 0.01 and abs(values.max() + 11.6) < 0.1       # the book: about 0.59, about -11.6
assert abs(corridor_value(0.95) + 44) < 1 and abs(corridor_value(0.05) + 82) < 1
# one fixed action in every square: the agent never reaches the goal
for a in ("right", "left"):
    pos = 0
    for _ in range(1000):
        move = 1 if a == "right" else -1
        pos = max(0, pos - move if pos == 1 else pos + move)
        if pos == 3:
            break
    p(f"always {a}: reaches the goal within 1,000 steps / square after them", f"{pos == 3} / {pos + 1}")
    assert pos != 3
# the agent that knows its square: right, then left (which moves right), then right: 3 steps
pos, steps = 0, 0
for a in ("right", "left", "right"):
    move = 1 if a == "right" else -1
    pos += -move if pos == 1 else move
    steps += 1
assert pos == 3 and steps == 3

# ============================================================ charts ====
cs.apply()

# Figure 1: the 4x4 grid at +1 per step, values and greedy arrows
fig, ax = plt.subplots(figsize=(5.2, 5.2))
V2 = vals[2.0]
arrow = {"up": (0, 0.28), "down": (0, -0.28), "right": (0.28, 0), "left": (-0.28, 0)}
for cell in range(16):
    r, col = divmod(cell, 4)
    end = cell in (0, 15)
    ax.add_patch(plt.Rectangle((col, 3 - r), 1, 1, facecolor=cs.GREY if end else "none",
                               alpha=0.35 if end else 1, edgecolor=cs.INK, lw=0.8))
    if end:
        ax.text(col + 0.5, 3 - r + 0.5, "end", ha="center", va="center", fontsize=10)
        continue
    ax.text(col + 0.08, 3 - r + 0.92, str(cell), fontsize=8, va="top")
    ax.text(col + 0.5, 3 - r + 0.18, f"+{V2[cell]:.0f}", ha="center", fontsize=10, color=cs.BLUE)
    for a in pols[2.0][cell]:
        dx, dy = arrow[a]
        ax.annotate("", (col + 0.5 + dx, 3 - r + 0.55 + dy), (col + 0.5, 3 - r + 0.55),
                    arrowprops={"arrowstyle": "-|>", "color": cs.MAROON, "lw": 1.6})
ax.set_xlim(0, 4)
ax.set_ylim(0, 4)
ax.set_aspect("equal")
ax.axis("off")
cs.title(ax, "Reward +1 per step: values and greedy actions")
cs.save(fig, OUT / "plus-one-grid.svg")

# The reading map beside the text: the 4x4 grid with its state numbers and the two end corners, no values.
# Each square's fill has the gid cell-r-c, so the page can outline the state a phrase names. No title.
fig, ax = plt.subplots(figsize=(3.4, 3.4))
for cell in range(16):
    r, col = divmod(cell, 4)
    end = cell in (0, 15)
    ax.add_patch(plt.Rectangle((col, 3 - r), 1, 1, facecolor=cs.GREY, alpha=0.35 if end else 0,
                               edgecolor="none", gid=f"cell-{r}-{col}"))
    ax.add_patch(plt.Rectangle((col, 3 - r), 1, 1, facecolor="none", edgecolor=cs.GREY, lw=0.8))
    ax.text(col + 0.5, 3 - r + 0.5, "end" if end else str(cell), ha="center", va="center", fontsize=15)
ax.set_xlim(-0.03, 4.03)
ax.set_ylim(-0.03, 4.03)
ax.set_aspect("equal")
ax.axis("off")
cs.save(fig, OUT / "map.svg")

# Figure 2: corridor, value of the start against the probability of right
fig, ax = plt.subplots(figsize=(8, 4.2))
show = (grid >= 0.05) & (grid <= 0.95)
ax.plot(grid[show], values[show], color=cs.MAROON, lw=2, label="agent that sees the same thing in every square")
ax.axhline(-3, color=cs.BLUE, lw=1.5, ls="--", label="agent that knows its square")
cs.note(ax, f"best: right with probability {best:.2f}, value {values.max():.2f}".replace("-", "−"),
        (best, values.max()), (-40, -60))
cs.note(ax, f"right with probability 0.95: {corridor_value(0.95):.1f}".replace("-", "−"),
        (0.95, corridor_value(0.95)), (-150, -20))
cs.note(ax, f"right with probability 0.05: {corridor_value(0.05):.1f}".replace("-", "−"),
        (0.05, corridor_value(0.05)), (20, 0))
ax.set_xlabel("Probability of choosing right (the same in every square)")
ax.set_ylabel("Value of the start square (minus the expected steps)")
ax.set_ylim(-90, 0)
cs.title(ax, "Short corridor: value of the start square against the probability of right")
ax.legend()
cs.save(fig, OUT / "corridor.svg")
