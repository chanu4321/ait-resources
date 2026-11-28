import numpy as np


def recall_at_k(recommended, relevant, k=20):
    """Share of the next watches that made it into the top k."""
    return len(set(recommended[:k]) & set(relevant)) / max(1, len(relevant))


def ndcg_at_k(recommended, relevant, k=20):
    """Like recall, but a hit at #1 counts more than a hit at #20."""
    rel = set(relevant)
    dcg = sum(1 / np.log2(i + 2) for i, v in enumerate(recommended[:k]) if v in rel)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / ideal if ideal else 0.0
