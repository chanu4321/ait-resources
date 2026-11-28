"""Offline evaluation: train on history, check how many of each user's next 5 watches land in the top 20."""
import time
from collections import Counter
import numpy as np

from recsys.data import generate
from recsys.recommender import FeedRecommender
from recsys.candidates import retrieve
from recsys.metrics import recall_at_k, ndcg_at_k


def main(n_eval=1000):
    t = time.time()
    data = generate()
    rec = FeedRecommender(data.catalog, data.history).train(data.history)
    from recsys.features import FEATURES
    print(f"trained in {time.time() - t:.1f} s; ranker weights:", {f: round(float(w), 2) for f, w in zip(FEATURES, rec.ranker.w)})
    t = time.time()
    trees = FeedRecommender(data.catalog, data.history).train(data.history, model="trees")
    print(f"boosted trees trained in {time.time() - t:.1f} s")
    users = list(data.history)[-n_eval:]
    cat = data.catalog.category
    systems = {
        "1. most popular overall": lambda h: [v for v in rec.popular.top(len(h) + 40) if v not in set(h)][:20],
        "2. popular in your categories": lambda h: [v for c, _ in Counter(int(cat[x]) for x in h).most_common(2)
                                                    for v in rec.popular.by_category[c] if v not in set(h)][:20],
        "3. co-visitation only": lambda h: [v for v, _ in rec.covis.score(h).most_common() if v not in set(h)][:20],
        "4. retrieve + ranker": lambda h: rec.recommend(h, diverse=False),
        "4b. retrieve + boosted trees": lambda h: trees.recommend(h, diverse=False),
        "5. + diversity re-rank": lambda h: rec.recommend(h, diverse=True),
    }
    for name, f in systems.items():
        r, n, top_share, ms = [], [], [], []
        for u in users:
            s = time.perf_counter()
            out = f(data.history[u])
            ms.append((time.perf_counter() - s) * 1000)
            r.append(recall_at_k(out, data.future[u]))
            n.append(ndcg_at_k(out, data.future[u]))
            top_share.append(Counter(int(data.catalog.creator[v]) for v in out).most_common(1)[0][1] / max(1, len(out)))
        print(f"{name:32s} recall@20 {np.mean(r):.3f}  ndcg@20 {np.mean(n):.3f}  "
              f"max share of one creator {np.mean(top_share):.2f}  p95 {np.percentile(ms, 95):.1f} ms")
    cands = [len(retrieve(data.history[u], rec.popular, rec.covis, cat)[0]) for u in users[:200]]
    hit = np.mean([len(set(retrieve(data.history[u], rec.popular, rec.covis, cat)[0]) & set(data.future[u])) / 5 for u in users[:500]])
    print(f"candidates per user: ~{int(np.mean(cands))} of {len(cat)} videos; retrieval recall (ceiling for ranking): {hit:.3f}")


if __name__ == "__main__":
    main()
