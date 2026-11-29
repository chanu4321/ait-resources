"""Learning to rank: a linear scorer trained on pairs, in numpy.

For every click we push the clicked product above the other results on that
page (pairwise logistic loss, as in RankNet). Each click can be weighted by
1 / propensity of the position it was clicked at: inverse propensity scoring.
"""
import numpy as np


class PairwiseRanker:
    def __init__(self, steps=300, lr=0.5, l2=1e-4):
        self.steps, self.lr, self.l2 = steps, lr, l2

    def fit(self, pos, neg, weight):
        """pos[i] should score above neg[i], with importance weight[i]."""
        both = np.vstack([pos, neg])
        self.mu, self.sd = both.mean(0), both.std(0) + 1e-9
        d = self._z(pos) - self._z(neg)
        wt = np.asarray(weight, float) / np.mean(weight)
        self.w = np.zeros(pos.shape[1])
        for _ in range(self.steps):
            m = np.clip(d @ self.w, -30, 30)
            pull = wt / (1 + np.exp(m))      # big when the pair is wrong
            grad = -(pull[:, None] * d).mean(0) + self.l2 * self.w
            self.w -= self.lr * grad
        return self

    def _z(self, X):
        return (X - self.mu) / self.sd

    def score(self, X):
        return self._z(X) @ self.w


def click_pairs(sessions, catalog, propensity=None):
    """Clicked result vs every other result on the same page.
    Weight = 1 (naive) or 1 / propensity of the clicked position (IPS)."""
    pos, neg, w = [], [], []
    for s in sessions:
        X = catalog[s["q"]][1]
        shown = s["shown"]
        for r in np.flatnonzero(s["clicks"]):
            others = np.delete(shown, r)
            pos.append(np.repeat(X[shown[r]][None], len(others), 0))
            neg.append(X[others])
            ips = 1.0 if propensity is None else 1.0 / propensity[r]
            w.append(np.full(len(others), ips))
    return np.vstack(pos), np.vstack(neg), np.concatenate(w)


def label_pairs(queries, catalog, per_item=20, seed=0):
    """The skyline: pairs from the true grades, as if humans judged it all."""
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for q in queries:
        _, X, g = catalog[q]
        for i in np.flatnonzero(g >= 1):
            lower = np.flatnonzero(g < g[i])
            if len(lower):
                j = rng.choice(lower, size=min(per_item, len(lower)),
                               replace=False)
                pos.append(np.repeat(X[i][None], len(j), 0))
                neg.append(X[j])
    pos, neg = np.vstack(pos), np.vstack(neg)
    return pos, neg, np.ones(len(pos))
