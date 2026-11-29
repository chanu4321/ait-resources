"""Retrieval: an inverted index scored with BM25, plus query expansion."""
import math
from collections import Counter, defaultdict

import numpy as np

from .data import TYPES

# shopper's word -> the word sellers use. In a real store you'd mine these
# from query rewrites ("chappal" then "slippers") or use embeddings.
SYNONYMS = {s: word for word, syns in TYPES.values() for s in syns}


def expand(query):
    return [SYNONYMS.get(w, w) for w in query]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.len = np.array([len(d) for d in docs])
        self.avg = self.len.mean()
        self.postings = defaultdict(list)       # word -> [(doc, count)]
        for i, d in enumerate(docs):
            for w, c in Counter(d).items():
                self.postings[w].append((i, c))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.postings.items()}

    def scores(self, query):
        """Only documents that contain a query word get a score."""
        out = defaultdict(float)
        for w in set(query):
            for doc, tf in self.postings.get(w, []):
                norm = 1 - self.b + self.b * self.len[doc] / self.avg
                sat = tf * (self.k1 + 1) / (tf + self.k1 * norm)
                out[doc] += self.idf[w] * sat
        return out

    def search(self, query, k=100):
        s = self.scores(query)
        top = sorted(s, key=lambda d: (-s[d], d))[:k]
        return top, np.array([s[d] for d in top])
