"""A small synthetic video platform: users with tastes, creators, videos, and watch histories.

Real feeds learn from logs like these. Synthetic data lets the tests be exact and repeatable.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Catalog:
    category: np.ndarray   # video -> category id
    creator: np.ndarray    # video -> creator id
    quality: np.ndarray    # video -> hidden quality (the model never sees it)


@dataclass
class Dataset:
    catalog: Catalog
    history: dict          # user -> list of video ids watched, in time order (what the model may use)
    future: dict           # user -> list of video ids watched next (what we try to predict)


def generate(n_users=3000, n_videos=2000, n_creators=300, n_categories=12, events=40, holdout=5, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    creator_cat = rng.integers(0, n_categories, n_creators)
    creator = rng.integers(0, n_creators, n_videos)
    category = np.where(rng.random(n_videos) < 0.85, creator_cat[creator], rng.integers(0, n_categories, n_videos))
    quality = rng.beta(2, 5, n_videos)
    by_cat = [np.flatnonzero(category == c) for c in range(n_categories)]
    by_creator = [np.flatnonzero(creator == k) for k in range(n_creators)]
    weight = quality ** 3                       # good videos get watched far more: a long tail

    def pick(pool):
        w = weight[pool]
        return int(rng.choice(pool, p=w / w.sum()))

    history, future = {}, {}
    for u in range(n_users):
        taste = rng.dirichlet(np.full(n_categories, 0.25))   # most users love 1-3 categories
        seen, last = [], None
        for _ in range(events):
            if last is not None and rng.random() < 0.3 and len(by_creator[creator[last]]) > 1:
                v = pick(by_creator[creator[last]])          # binge the same creator
            elif rng.random() < 0.8:
                v = pick(by_cat[rng.choice(n_categories, p=taste)])
            else:
                v = int(rng.integers(0, n_videos))           # random exploration
            if v in seen:
                continue
            seen.append(v)
            last = v
        history[u], future[u] = seen[:-holdout], seen[-holdout:]
    return Dataset(Catalog(category, creator, quality), history, future)
