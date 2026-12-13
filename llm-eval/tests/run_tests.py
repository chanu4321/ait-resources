"""Plain-Python tests: python tests/run_tests.py (a few seconds)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evals import judge, stats                                  # noqa: E402
from evals.gate import decide                                   # noqa: E402
from evals.graders import grade                                 # noqa: E402
from evals.universe import BASE_SKILL, run, sample_questions    # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    failed += 0 if ok else 1


rng = np.random.default_rng(11)

# 1. the naive eval is noisy: the same prompt often "wins" by 4+ points
d = []
for _ in range(2000):
    q = sample_questions(10, 10, rng)
    d.append(run(BASE_SKILL, q, rng).mean() - run(BASE_SKILL, q, rng).mean())
share = (np.abs(np.array(d)) >= 0.04).mean()
check("same prompt twice differs by 4+ points in over a third of runs", share > 0.33, f"{share:.0%}")

# 2. clustered error bars are wider than naive ones when questions share articles
q = sample_questions(200, 10, rng)
a = run(BASE_SKILL, q, rng)
r = stats.clustered_sem(a, q.article) / stats.sem(a)
check("clustered error > naive error", r > 1.1, f"{r:.2f}x")

# 3. pairing + resampling shrinks the error on a difference
a1, b1 = run(BASE_SKILL, q, rng), run(BASE_SKILL, q, rng)
a5, b5 = run(BASE_SKILL, q, rng, 5), run(BASE_SKILL, q, rng, 5)
_, se_unpaired = stats.unpaired(a1, b1)
_, se_paired5 = stats.paired(a5, b5)
check("paired, 5 answers: error under half of unpaired, 1 answer", se_paired5 < se_unpaired / 2,
      f"{se_paired5 * 100:.2f} vs {se_unpaired * 100:.2f} points")

# 4. the gate: ships only when the whole interval is above zero
check("gate ships a clear win", decide(0.05, 0.01) == "ship")
check("gate is unsure when the interval straddles zero", decide(0.01, 0.01) == "unsure")
check("gate blocks a clear regression", decide(-0.05, 0.01) == "block")

# 5. judge: biased order inflates wins; swapping removes the bias
equal = np.zeros(50_000, int)
fixed = judge.new_version_wins_fixed_order(equal, rng)
w, l, t = judge.new_version_wins_swapped(equal, rng)
check("fixed order: equal answers 'win' ~62%", abs(fixed - 0.625) < 0.01, f"{fixed:.1%}")
check("both orders: wins and losses balance", abs(w - l) < 0.01, f"{w:.1%} vs {l:.1%}")

# 6. code graders
check("grader passes a good reply", grade("Order #482913: refunded ₹640.", "#482913", 640)[0])
check("grader catches an over-refund", not grade("Order #482913: ₹900 back.", "#482913", 640)[0])
check("grader catches a phone number", not grade("#482913 call 9876543210", "#482913", 640)[0])

print("ALL PASSED" if failed == 0 else f"{failed} FAILED")
sys.exit(1 if failed else 0)
