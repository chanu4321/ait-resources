"""One function builds the features for training AND serving (no skew)."""
import numpy as np

from .data import TYPES, TYPE_NAMES

NAMES = ["bm25", "coverage", "type_match", "log_sales", "rating"]


def features(store, query, cands, bm25):
    """query: expanded words; cands: product ids; bm25: their scores."""
    q = set(query)
    X = np.zeros((len(cands), len(NAMES)))
    for i, p in enumerate(cands):
        title = set(store.titles[p])
        noun = TYPES[TYPE_NAMES[store.ptype[p]]][0]
        X[i] = [bm25[i],
                len(q & title) / len(q),           # share of query words
                float(noun in q),                  # right kind of product?
                np.log1p(store.sales[p]),
                store.rating[p]]
    return X
