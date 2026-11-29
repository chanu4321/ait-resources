"""How much does position alone matter? Measure it with a small experiment.

In a few sessions we swap the result at #1 with the one at #k, half the time.
Over both halves the same products sit at #1 and #k equally often, so any
difference in clicks between the two spots is caused by position alone:

    propensity(k) = clicks at #k / clicks at #1
"""
import numpy as np


def estimate(sessions, page=10):
    at1, atk = np.zeros(page + 1), np.zeros(page + 1)
    for s in sessions:
        k = s["swap_k"]
        if k:
            at1[k] += s["clicks"][0]
            atk[k] += s["clicks"][k - 1]
    p = np.ones(page + 1)
    p[2:] = atk[2:] / np.maximum(at1[2:], 1)
    return p[1:]                      # p[0] is #1 = 1.0
