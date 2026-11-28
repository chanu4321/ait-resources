"""Stage 1, retrieval: from thousands of videos down to a few hundred worth scoring. Fast and rough on purpose."""
from collections import Counter, defaultdict
import numpy as np


class Popular:
    """Most-watched videos overall, and per category. Also the cold-start answer."""

    def __init__(self, history: dict, category: np.ndarray):
        counts = Counter(v for vids in history.values() for v in vids)
        self.counts = counts
        self.global_top = [v for v, _ in counts.most_common()]
        per_cat = defaultdict(list)
        for v in self.global_top:
            per_cat[int(category[v])].append(v)
        self.by_category = per_cat

    def top(self, n):
        return self.global_top[:n]


class CoVisitation:
    """People who watched A also watched B: counted from consecutive watches. No training needed."""

    def __init__(self, history: dict, window: int = 3):
        pairs = defaultdict(Counter)
        for vids in history.values():
            for i, a in enumerate(vids):
                for b in vids[i + 1:i + 1 + window]:
                    pairs[a][b] += 1
                    pairs[b][a] += 1
        # normalise: a hit video shouldn't be related to everything
        self.neighbours = {}
        for a, c in pairs.items():
            total = sum(c.values())
            self.neighbours[a] = [(b, n / total) for b, n in c.most_common(50)]

    def score(self, recent: list) -> Counter:
        s = Counter()
        for rank, a in enumerate(reversed(recent[-10:])):     # the last video counts most
            decay = 0.8 ** rank
            for b, w in self.neighbours.get(a, []):
                s[b] += w * decay
        return s


def retrieve(user_history, popular: Popular, covis: CoVisitation, category, n_covis=200, n_cat=60, n_global=40):
    """Union of three cheap sources. Returns candidate ids and the co-visitation scores (a ranking feature)."""
    seen = set(user_history)
    covis_scores = covis.score(user_history)
    cands = [v for v, _ in covis_scores.most_common(n_covis)]
    if user_history:
        fav = Counter(int(category[v]) for v in user_history).most_common(2)
        for c, _ in fav:
            cands += popular.by_category[c][:n_cat]
    cands += popular.top(n_global)
    out, dedup = [], set()
    for v in cands:
        if v not in seen and v not in dedup:
            dedup.add(v)
            out.append(v)
    return out, covis_scores
