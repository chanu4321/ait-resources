"""Builds everything once: store, index, candidates + features, logs."""
import numpy as np

from . import logs, propensity
from .bm25 import BM25, expand
from .data import generate, grades
from .features import features

N_SESSIONS = 300_000
SWAP_SHARE = 0.05          # 5% of searches in the swap experiment
TEST_QUERIES = 600


def prepare(seed=7):
    store = generate(seed=seed)
    index = BM25([t for t in store.titles])
    catalog, truth = {}, {}
    for q, words in enumerate(store.queries):
        g = grades(store, q)
        words = expand(words)
        cands, s = index.search(words, k=100)
        cands = np.array(cands)
        catalog[q] = (cands, features(store, words, cands, s), g[cands])
        truth[q] = g
    order = np.random.default_rng(3).permutation(len(store.queries))
    test = [int(q) for q in order[:TEST_QUERIES]]
    train = [int(q) for q in order[TEST_QUERIES:]]
    train_cat = {q: catalog[q] for q in train}
    sessions = logs.simulate(store, train_cat, N_SESSIONS,
                             swap_share=SWAP_SHARE)
    normal = [s for s in sessions if not s["swap_k"]]
    return dict(store=store, index=index, catalog=catalog, truth=truth,
                train=train, test=test, sessions=sessions, normal=normal,
                propensity=propensity.estimate(sessions))
