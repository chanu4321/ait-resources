"""Offline metrics against the true (human-judged) grades."""
import numpy as np


def dcg(gains, k):
    g = np.asarray(gains[:k], float)
    return float(((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg_at_k(ranked_grades, all_grades, k=10):
    """1.0 = the best possible top k from the whole catalogue.
    A grade-3 result at #1 counts most; a 0 counts nothing."""
    ideal = dcg(sorted(all_grades, reverse=True), k)
    return dcg(ranked_grades, k) / ideal if ideal else 0.0


def recall(found, all_grades, min_grade=3):
    """Share of the exact matches (grade 3) that retrieval found."""
    good = np.flatnonzero(np.asarray(all_grades) >= min_grade)
    return len(set(found) & set(good)) / len(good) if len(good) else 1.0
