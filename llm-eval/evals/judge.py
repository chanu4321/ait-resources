"""An LLM judge that compares two answers, with the position bias measured in
Zheng et al. (2023, "Judging LLM-as-a-Judge", Table 2, GPT-4 as judge):
when the two answers are swapped, it gives a consistent verdict 65% of the
time, prefers whichever answer is shown first 30% of the time, and the second
one 5% of the time. We simulate that judge; no real LLM is called.
"""
import numpy as np

CONSISTENT, FIRST, SECOND = 0.65, 0.30, 0.05


def judge_once(better, rng, n):
    """Ask the judge n times which of (first, second) is better.
    better: the true winner per comparison: +1 first, -1 second, 0 equal.
    Returns +1 (first wins) or -1 (second wins) per comparison."""
    mode = rng.choice(3, size=n, p=[CONSISTENT, FIRST, SECOND])
    coin = np.where(rng.random(n) < 0.5, 1, -1)
    fair = np.where(better != 0, better, coin)   # equal answers: a coin flip
    return np.where(mode == 0, fair, np.where(mode == 1, 1, -1)), mode, fair


def new_version_wins_fixed_order(better_new, rng):
    """Naive: always show the new version's answer first."""
    v, _, _ = judge_once(better_new, rng, len(better_new))
    return (v == 1).mean()


# Fix from the paper: judge both orders; a win counts only if the same
# answer wins both times, otherwise it's a tie. Returns win, loss, tie rates.
def new_version_wins_swapped(better_new, rng):
    n = len(better_new)
    mode = rng.choice(3, size=n, p=[CONSISTENT, FIRST, SECOND])
    coin = np.where(rng.random(n) < 0.5, 1, -1)
    fair = np.where(better_new != 0, better_new, coin)
    # a consistent judge gives the same real verdict in both orders;
    # a biased one picks a position, so the two orders disagree -> tie
    win = (mode == 0) & (fair == 1)
    loss = (mode == 0) & (fair == -1)
    return win.mean(), loss.mean(), 1 - win.mean() - loss.mean()
