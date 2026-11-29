"""Search logs: what the current ranker showed, and what shoppers clicked.

Shoppers look at the top of the page first. Position r is looked at with
probability (1/r)^ETA (the model used by Joachims et al., 2017). A looked-at
result is clicked with a probability that depends only on its true grade.
"""
import numpy as np

ETA = 1.0
CLICK = {0: 0.05, 1: 0.15, 2: 0.45, 3: 0.85}  # P(click | seen, grade)
PAGE = 10


def examined(rank):
    return (1.0 / rank) ** ETA


def production_scores(X):
    """Today's ranker: BM25 plus a big boost for best sellers."""
    return X[:, 0] + 1.5 * X[:, 3]


def simulate(store, catalog, n_sessions, seed=11, swap_share=0.0):
    """catalog[q] = (cands, X, grades). Returns logged sessions.

    swap_share: share of traffic in a randomized experiment that swaps the
    result at #1 with the one at #k (k random), half the time.
    """
    rng = np.random.default_rng(seed)
    qs = rng.choice(len(store.queries), size=n_sessions, p=store.freq)
    sessions = []
    for q in qs:
        if q not in catalog:
            continue
        cands, X, g = catalog[q]
        order = np.argsort(-production_scores(X), kind="stable")[:PAGE]
        k = 0
        if rng.random() < swap_share and len(order) >= 2:
            k = int(rng.integers(2, len(order) + 1))
            if rng.random() < 0.5:
                order = order.copy()
                order[[0, k - 1]] = order[[k - 1, 0]]
        ranks = np.arange(1, len(order) + 1)
        seen = rng.random(len(order)) < examined(ranks)
        p_click = np.array([CLICK[int(g[i])] for i in order])
        clicks = seen & (rng.random(len(order)) < p_click)
        sessions.append({"q": int(q), "shown": order, "clicks": clicks,
                         "swap_k": k})
    return sessions


def ctr_by_position(sessions):
    c = np.zeros(PAGE)
    n = np.zeros(PAGE)
    for s in sessions:
        m = len(s["shown"])
        c[:m] += s["clicks"]
        n[:m] += 1
    return c / np.maximum(n, 1)
