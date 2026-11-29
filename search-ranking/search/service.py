"""The serving path: retrieve -> features -> rank -> re-rank."""
from collections import Counter

import numpy as np

from .bm25 import expand
from .data import BRANDS
from .features import features


class SearchService:
    def __init__(self, store, index, ranker, retrieve=100, per_brand=3):
        self.store, self.index, self.ranker = store, index, ranker
        self.retrieve, self.per_brand = retrieve, per_brand
        self.bestsellers = list(np.argsort(-store.sales, kind="stable"))

    def search(self, query, k=10):
        words = expand([w.lower() for w in query])
        cands, bm25 = self.index.search(words, self.retrieve)
        if not cands:                       # nothing matched: never empty
            return self.bestsellers[:k]
        X = features(self.store, words, cands, bm25)   # same as training
        order = np.argsort(-self.ranker.score(X), kind="stable")
        ranked = [cands[i] for i in order]
        return self.rerank(ranked, words)[:k]

    def rerank(self, ranked, words):
        """Product rule: at most 3 per brand, unless the query names one."""
        if any(w in BRANDS for w in words):
            return ranked
        out, rest, n = [], [], Counter()
        for p in ranked:
            b = self.store.brand[p]
            (out if n[b] < self.per_brand else rest).append(p)
            n[b] += 1
        return out + rest
