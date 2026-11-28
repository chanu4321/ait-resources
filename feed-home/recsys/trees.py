"""The "obvious upgrade": gradient-boosted trees, in plain numpy.

Each round fits a small tree (depth 2) to the gradient of the log loss,
then adds a damped copy of it.
Splits are searched on 16 quantile thresholds per feature, the way
histogram GBDTs (LightGBM, XGBoost) do.
"""
import numpy as np


class BoostedTreesRanker:
    def __init__(self, rounds=150, lr=0.1, depth=2, bins=16, min_leaf=50,
                 l2=1.0):
        self.rounds, self.lr, self.depth = rounds, lr, depth
        self.bins, self.min_leaf, self.l2 = bins, min_leaf, l2

    def fit(self, X, y):
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.cuts = [np.unique(np.quantile(X[:, j], qs))
                     for j in range(X.shape[1])]
        pos = y.mean()
        w = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))  # rare positives
        self.base = np.log(pos / (1 - pos))
        f = np.full(len(y), self.base)
        self.trees = []
        for _ in range(self.rounds):
            p = 1 / (1 + np.exp(-f))
            g, h = (p - y) * w, p * (1 - p) * w  # gradient, hessian
            tree = self._grow(X, g, h, np.arange(len(y)), self.depth)
            self.trees.append(tree)
            f += self.lr * self._predict(tree, X)
        return self

    def _leaf(self, g, h):
        return {"value": -g.sum() / (h.sum() + self.l2)}

    def _grow(self, X, g, h, idx, depth):
        if depth == 0 or len(idx) < 2 * self.min_leaf:
            return self._leaf(g[idx], h[idx])
        G, Hs = g[idx].sum(), h[idx].sum()
        best = (0.0, None, None)
        for j, cuts in enumerate(self.cuts):
            x = X[idx, j]
            for c in cuts:
                left = x <= c
                n = left.sum()
                if n < self.min_leaf or len(idx) - n < self.min_leaf:
                    continue
                gl, hl = g[idx][left].sum(), h[idx][left].sum()
                gain = (gl**2 / (hl + self.l2)
                        + (G - gl)**2 / (Hs - hl + self.l2)
                        - G**2 / (Hs + self.l2))
                if gain > best[0]:
                    best = (gain, j, c)
        if best[1] is None:
            return self._leaf(g[idx], h[idx])
        _, j, c = best
        left = X[idx, j] <= c
        return {"j": j, "c": c,
                "l": self._grow(X, g, h, idx[left], depth - 1),
                "r": self._grow(X, g, h, idx[~left], depth - 1)}

    def _predict(self, node, X):
        if "value" in node:
            return np.full(len(X), node["value"])
        out = np.empty(len(X))
        left = X[:, node["j"]] <= node["c"]
        out[left] = self._predict(node["l"], X[left])
        out[~left] = self._predict(node["r"], X[~left])
        return out

    def score(self, X):
        f = np.full(len(X), self.base)
        for t in self.trees:
            f += self.lr * self._predict(t, X)
        return 1 / (1 + np.exp(-f))
