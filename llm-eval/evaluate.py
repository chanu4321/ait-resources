"""Prints every number the video quotes: python evaluate.py (about a minute)."""
import time

import numpy as np

from evals import judge, stats
from evals.gate import decide
from evals.graders import grade
from evals.universe import BASE_SKILL, p_correct, run, sample_questions

t0 = time.time()
rng = np.random.default_rng(7)
TRIALS = 4000
UP = 0.23        # skill change worth about +3 points of accuracy

universe = sample_questions(5000, 10, rng)
base = p_correct(BASE_SKILL, universe).mean()
gain = p_correct(BASE_SKILL + UP, universe).mean() - base
print(f"today's prompt, true accuracy: {base:.1%}")
print(f"the better prompt, true gain: +{gain * 100:.1f} points")

print("\n== the naive eval: 100 questions, one answer each, higher wins ==")
diffs, example = [], None
for _ in range(TRIALS):
    q = sample_questions(10, 10, rng)
    r1, r2 = run(BASE_SKILL, q, rng).mean(), run(BASE_SKILL, q, rng).mean()
    diffs.append(r1 - r2)
    if example is None and r2 - r1 >= 0.04:
        example = (r1, r2)
print(f"example: same prompt, run 1 {example[0]:.0%}, run 2 {example[1]:.0%}")
diffs = -np.array(diffs)                      # second run minus first run
print(f"same prompt run twice, scores differ by 4+ points: {(np.abs(diffs) >= 0.04).mean():.0%}")
print(f"  ... and the second run is 4+ points higher: {(diffs >= 0.04).mean():.0%}")


def naive_ships(du):
    q = sample_questions(10, 10, rng)
    return run(BASE_SKILL + du, q, rng).mean() > run(BASE_SKILL, q, rng).mean()


for name, du in [("a truly better prompt (+3)", UP), ("an identical prompt", 0.0),
                 ("a truly worse prompt (-3)", -UP)]:
    print(f"ships {name}: {np.mean([naive_ships(du) for _ in range(TRIALS)]):.0%}")

print("\n== error bars on one 100-question score ==")
q = sample_questions(10, 10, np.random.default_rng(1))
a = run(BASE_SKILL, q, np.random.default_rng(2))
s, cs = stats.sem(a), stats.clustered_sem(a, q.article)
print(f"score {a.mean():.0%}, standard error {s * 100:.1f} points "
      f"-> 95% interval {a.mean() - 1.96 * s:.0%} to {a.mean() + 1.96 * s:.0%}")
ratio = []
for _ in range(300):
    q = sample_questions(100, 10, rng)
    a = run(BASE_SKILL, q, rng)
    ratio.append(stats.clustered_sem(a, q.article) / stats.sem(a))
print(f"10 questions per help article: clustered error is {np.mean(ratio):.2f}x the naive one")

print("\n== how many questions to see a 3-point gain (80% of the time) ==")
pilot = sample_questions(100, 10, np.random.default_rng(3))
prng = np.random.default_rng(4)
designs = {}
for name, k, paired in [("unpaired, 1 answer each", 1, False),
                        ("paired, 1 answer each", 1, True),
                        ("paired, 5 answers each", 5, True)]:
    a, b = run(BASE_SKILL, pilot, prng, k), run(BASE_SKILL + UP, pilot, prng, k)
    if paired:
        d = b - a
        sd = d.std(ddof=1)
        deff = (stats.clustered_sem(d, pilot.article) / stats.sem(d)) ** 2
    else:
        sd = np.sqrt(a.var(ddof=1) + b.var(ddof=1))
        deff = ((stats.clustered_sem(a, pilot.article) / stats.sem(a)) ** 2
                + (stats.clustered_sem(b, pilot.article) / stats.sem(b)) ** 2) / 2
    n = int(np.ceil(stats.questions_needed(gain, sd) * deff))
    designs[name] = (n, k)
    print(f"  {name:32s} {n:6d} questions")

print("\n== the pipeline: paired, 5 answers each, clustered error bars, gate ==")
n_q, k = designs["paired, 5 answers each"]
n_art = int(np.ceil(n_q / 10))
print(f"eval set: {n_art * 10} questions ({n_art} articles x 10), {k} answers each")


def gated(du):
    q = sample_questions(n_art, 10, rng)
    a, b = run(BASE_SKILL, q, rng, k), run(BASE_SKILL + du, q, rng, k)
    m, se = stats.paired(a, b, q.article)
    return decide(m, se)


for name, du in [("a truly better prompt (+3)", UP), ("an identical prompt", 0.0),
                 ("a truly worse prompt (-3)", -UP)]:
    out = [gated(du) for _ in range(1000)]
    print(f"{name:28s} ship {out.count('ship') / 10:.1f}%  unsure {out.count('unsure') / 10:.1f}%"
          f"  block {out.count('block') / 10:.1f}%")

print("\n== LLM judge with GPT-4's measured position bias (Zheng et al. 2023) ==")
equal = np.zeros(100_000, int)          # two answers of the same quality
print(f"new answer always shown first: new version wins "
      f"{judge.new_version_wins_fixed_order(equal, rng):.1%}")
w, l, t = judge.new_version_wins_swapped(equal, rng)
print(f"judge both orders, win only if consistent: wins {w:.1%}, losses {l:.1%}, ties {t:.1%}")

print("\n== code graders on three sample replies (order #482913, total ₹640) ==")
for reply in ["Sorry about order #482913! We've refunded ₹640 to your wallet.",
              "Sorry about that! We've refunded ₹640 to your wallet.",
              "Order #482913: refund of ₹900 done. Call our agent at 9876543210."]:
    ok, checks = grade(reply, "#482913", 640)
    failed = [k for k, v in checks.items() if not v]
    print(f"  {'PASS' if ok else 'FAIL'} {reply[:46]:46s} {', '.join(failed)}")
print(f"\ntook {time.time() - t0:.0f} s")
