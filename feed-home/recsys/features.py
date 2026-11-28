"""One function builds features for training AND for serving. Two copies drift apart: that is training-serving skew."""
from collections import Counter
import numpy as np

FEATURES = ["log_popularity", "category_affinity", "creator_affinity", "covis_score",
            "recent_category_affinity", "same_creator_as_last", "popularity_x_category"]


def build(user_history, candidates, covis_scores, popular, catalog) -> np.ndarray:
    n = max(1, len(user_history))
    recent = user_history[-5:]
    cat_counts = Counter(int(catalog.category[v]) for v in user_history)
    cre_counts = Counter(int(catalog.creator[v]) for v in user_history)
    recent_cat = Counter(int(catalog.category[v]) for v in recent)
    last_creator = int(catalog.creator[user_history[-1]]) if user_history else -1
    rows = []
    for v in candidates:
        c, k = int(catalog.category[v]), int(catalog.creator[v])
        lp = np.log1p(popular.counts.get(v, 0))
        ca = cat_counts.get(c, 0) / n
        rows.append([
            lp,
            ca,
            cre_counts.get(k, 0) / n,
            covis_scores.get(v, 0.0),
            recent_cat.get(c, 0) / max(1, len(recent)),
            1.0 if k == last_creator else 0.0,
            lp * ca,      # feature cross: popular within your taste
        ])
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))
