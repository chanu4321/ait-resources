"""The whole feed: retrieve -> rank -> re-rank, with a cold-start path."""
import numpy as np

from . import features
from .candidates import CoVisitation, Popular, retrieve
from .ranker import LogisticRanker
from .trees import BoostedTreesRanker
from .rerank import diversify


class FeedRecommender:
    def __init__(self, catalog, train_history: dict):
        self.catalog = catalog
        self.popular = Popular(train_history, catalog.category)
        self.covis = CoVisitation(train_history)
        self.ranker = None

    def train(self, train_history: dict, max_users=1500, seed=0, model="logistic"):
        """Labels come from the future: hide each user's last 20% of watches and learn to predict them."""
        rng = np.random.default_rng(seed)
        users = list(train_history)
        rng.shuffle(users)
        X, y = [], []
        for u in users[:max_users]:
            vids = train_history[u]
            cut = int(len(vids) * 0.8)
            past, nxt = vids[:cut], set(vids[cut:])
            if not past or not nxt:
                continue
            cands, cs = retrieve(past, self.popular, self.covis, self.catalog.category)
            X.append(features.build(past, cands, cs, self.popular, self.catalog))
            y.append(np.array([1.0 if v in nxt else 0.0 for v in cands]))
        ranker = LogisticRanker() if model == "logistic" else BoostedTreesRanker()
        self.ranker = ranker.fit(np.vstack(X), np.concatenate(y))
        return self

    def recommend(self, user_history, k=20, diverse=True):
        if not user_history:
            return self.popular.top(k)                      # cold start: what's popular
        cands, cs = retrieve(user_history, self.popular, self.covis, self.catalog.category)
        scores = self.ranker.score(features.build(user_history, cands, cs, self.popular, self.catalog))
        ranked = [cands[i] for i in np.argsort(-scores)]
        return diversify(ranked, self.catalog.creator, k) if diverse else ranked[:k]
