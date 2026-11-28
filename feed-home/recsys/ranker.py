"""Stage 2, ranking: a model scores each candidate by how likely this user is to watch it.

Logistic regression in plain numpy: enough to show the idea. In production this is usually gradient-boosted trees
or a neural network, trained the same way: features of (user, video) -> did they watch it?
"""
import numpy as np


class LogisticRanker:
    def __init__(self, lr=0.1, epochs=300, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        pos = y.mean()
        weight = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))   # rare positives
        for _ in range(self.epochs):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = (p - y) * weight
            self.w -= self.lr * (Z.T @ g / len(y) + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def score(self, X):
        return 1 / (1 + np.exp(-(((X - self.mu) / self.sd) @ self.w + self.b)))
