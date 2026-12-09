# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Numbers and chart for the post "Exploration: when to try something worse on purpose".

The 10-armed testbed of Sutton and Barto (2nd edition, section 2.3): each problem has ten actions
whose true values q*(a) are drawn from a normal distribution with mean 0 and variance 1; a reward
is drawn from a normal distribution with mean q*(a) and variance 1. The learner is the book's
"simple bandit algorithm" (section 2.4): estimates start at 0, sample averages computed
incrementally, epsilon-greedy selection with ties broken at random.
Part 1 runs one problem by hand (true values and rewards rounded to two decimals, so every
estimate can be redone from the table). Part 2 repeats the book's comparison over 2,000 runs of
1,000 steps (Figure 2.2). Part 3 is optimistic initial values with a constant step size 0.1
(section 2.6, Figure 2.3).
Run:  uv run examples/exploration-try-something-worse/bandit.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chartstyle as cs  # noqa: E402

OUT = cs.out_dir("exploration-try-something-worse")
K, STEPS, RUNS = 10, 1000, 2000
EPSILONS = (0.0, 0.01, 0.1)


def p(label, value):
    print(f"{label:<66} {value}")


def simple_bandit(q_true, eps, steps, rng):
    """The book's simple bandit algorithm on one problem; rewards rounded to two decimals."""
    Q, N, log = np.zeros(K), np.zeros(K), []
    for t in range(steps):
        if rng.random() < eps:
            a = int(rng.integers(K))                                # a random action
        else:
            a = int(rng.choice(np.flatnonzero(Q == Q.max())))       # a greedy action, ties at random
        r = round(float(rng.normal(q_true[a])), 2)
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]                                   # equation 2.3
        log.append((a, r, Q.copy()))
    return Q, N, log


# --- part 1: one problem, worked by hand --------------------------------------------------------
q_true = np.random.default_rng(28).normal(size=K).round(2)
best = int(q_true.argmax())
print("Part 1: one problem of the testbed (actions numbered 1 to 10)")
p("true values q*(a), actions 1 to 10", " ".join(f"{v:+.2f}" for v in q_true))
p("best action / its true value", f"{best + 1} / {q_true[best]:+.2f}")

Qg, Ng, logg = simple_bandit(q_true, 0.0, STEPS, np.random.default_rng(128))
Qe, Ne, loge = simple_bandit(q_true, 0.1, STEPS, np.random.default_rng(128))

print("greedy, first eight steps: step, action, reward, times taken, sum of its rewards, estimate")
sums = np.zeros(K, dtype=int)                                       # sums in hundredths, exact
for t, (a, r, Q) in enumerate(logg[:8], start=1):
    sums[a] += round(r * 100)
    n = sum(1 for b, _, _ in logg[:t] if b == a)
    est = sums[a] / 100 / n
    assert abs(est - Q[a]) < 1e-9
    p(f"  step {t}", f"action {a + 1}  reward {r:+.2f}  n {n}  sum {sums[a] / 100:+.2f}  estimate {est:+.4f}")
# step 4 by the incremental rule, from the digits of the table
q3, r4 = 1.445, 0.17
p("step 4 by equation 2.3: 1.445 + (0.17 - 1.445) / 3", f"{q3 + (r4 - q3) / 3:.4f}")
assert abs((q3 + (r4 - q3) / 3) - 1.02) < 1e-12

stuck = logg[1][0]
lowest = min(Q[stuck] for _, _, Q in logg[1:])
p("greedy: action it stays on / its true value", f"{stuck + 1} / {q_true[stuck]:+.2f}")
p("greedy: lowest estimate of that action, steps 2 to 1000", f"{lowest:+.4f}")
p("greedy: times each action was taken, actions 1 to 10", " ".join(str(int(v)) for v in Ng))
p("epsilon 0.1: times each action was taken, actions 1 to 10", " ".join(str(int(v)) for v in Ne))
p("final estimates, greedy, actions 1 to 10", " ".join(f"{v:+.2f}" for v in Qg))
p("final estimates, epsilon 0.1, actions 1 to 10", " ".join(f"{v:+.2f}" for v in Qe))
p("average reward per step over 1,000 steps, greedy / epsilon 0.1",
  f"{np.mean([r for _, r, _ in logg]):.2f} / {np.mean([r for _, r, _ in loge]):.2f}")
p("epsilon 0.1: first step it took the best action", next(i for i, (a, _, _) in enumerate(loge, 1) if a == best))
assert Ng[best] == 0 and Ne.argmax() == best and lowest > 0


# --- part 2: the testbed, 2,000 runs ------------------------------------------------------------
def testbed(eps, q0=0.0, alpha=None, seed=0):
    """Average reward and share of runs on the best action, per step, over RUNS problems.
    Same algorithm as simple_bandit, all runs at once; tiny noise breaks ties at random."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(RUNS, K))
    opt = q.argmax(axis=1)
    Q, N = np.full((RUNS, K), q0), np.zeros((RUNS, K))
    rows = np.arange(RUNS)
    reward, optimal = np.zeros(STEPS), np.zeros(STEPS)
    for t in range(STEPS):
        greedy = (Q + rng.random((RUNS, K)) * 1e-9).argmax(axis=1)
        a = np.where(rng.random(RUNS) < eps, rng.integers(K, size=RUNS), greedy)
        r = rng.normal(q[rows, a])
        N[rows, a] += 1
        step = 1 / N[rows, a] if alpha is None else alpha
        Q[rows, a] += step * (r - Q[rows, a])
        reward[t], optimal[t] = r.mean(), (a == opt).mean()
    return reward, optimal, q.max(axis=1).mean()


print("\nPart 2: the testbed, 2,000 runs of 1,000 steps")
res = {eps: testbed(eps) for eps in EPSILONS}
p("best possible reward per step (mean of each run's best true value)", f"{res[0.0][2]:.2f}")
for eps, (rew, opt, _) in res.items():
    name = "greedy" if eps == 0 else f"epsilon {eps}"
    p(f"{name}: average reward, steps 901 to 1000", f"{rew[-100:].mean():.2f}")
    p(f"{name}: % of runs on the best action, step 100 / step 1000", f"{100 * opt[99]:.0f}% / {100 * opt[-1]:.0f}%")
p("epsilon 0.1: highest % on the best action, any step", f"{100 * res[0.1][1].max():.1f}%")
p("ceiling at epsilon 0.1: 1 - 0.1 + 0.1 / 10", f"{1 - 0.1 + 0.1 / 10:.2f}")
p("greedy: average reward, steps 1 to 10 / epsilon 0.1, steps 1 to 10",
  f"{res[0.0][0][:10].mean():.2f} / {res[0.1][0][:10].mean():.2f}")
assert 0.25 < res[0.0][1][-1] < 0.42                               # the book: about one third
assert res[0.0][0][-100:].mean() < res[0.01][0][-100:].mean() < res[0.1][0][-100:].mean()

print("\nPart 3: optimistic initial values, constant step size 0.1 (section 2.6)")
_, opt_hi, _ = testbed(0.0, q0=5.0, alpha=0.1)
_, opt_lo, _ = testbed(0.1, q0=0.0, alpha=0.1)
p("greedy, estimates start at +5: % on the best action, step 100 / 1000", f"{100 * opt_hi[99]:.0f}% / {100 * opt_hi[-1]:.0f}%")
p("epsilon 0.1, estimates start at 0: % on the best action, step 100 / 1000", f"{100 * opt_lo[99]:.0f}% / {100 * opt_lo[-1]:.0f}%")
assert opt_hi[-1] > opt_lo[-1]

# --- chart: the book's Figure 2.2 reproduced ------------------------------------------------------
cs.apply()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.8 * 2))
x = np.arange(1, STEPS + 1)
colour = {0.0: cs.GREY, 0.01: cs.BLUE, 0.1: cs.MAROON}
label = {0.0: "greedy (ε = 0)", 0.01: "ε-greedy, ε = 0.01", 0.1: "ε-greedy, ε = 0.1"}
for eps, (rew, opt, _) in res.items():
    ax1.plot(x, rew, color=colour[eps], lw=1.1, label=label[eps])
    ax2.plot(x, 100 * opt, color=colour[eps], lw=1.1, label=label[eps])
ax1.axhline(res[0.0][2], color=cs.GREY, lw=0.8, ls="--", label="_")
cs.note(ax1, f"best possible, {res[0.0][2]:.2f}", (60, res[0.0][2]), (0, 6), dot=False)
ax1.set_ylim(-0.1, 1.75)
ax1.set_xlabel("Step")
ax1.set_ylabel("Average reward (over 2,000 runs)")
cs.title(ax1, "Average reward at each step", 1)
ax1.legend()
ax2.set_ylim(0, 100)
ax2.set_xlabel("Step")
ax2.set_ylabel("Runs on the best action (%)")
cs.title(ax2, "How often the best action is taken", 2)
for eps, dy in ((0.1, 12), (0.01, -14), (0.0, -14)):
    v = 100 * res[eps][1][-1]
    cs.note(ax2, f"{v:.0f}% at step 1,000", (STEPS, v), (-30, dy))
ax2.legend()
cs.save(fig, OUT / "testbed.svg")
