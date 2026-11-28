"""Plain-Python tests: python tests/run_tests.py"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recsys.data import generate                      # noqa: E402
from recsys.metrics import recall_at_k                # noqa: E402
from recsys.recommender import FeedRecommender        # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    failed += 0 if ok else 1


data = generate()
rec = FeedRecommender(data.catalog, data.history).train(data.history)
test_users = list(data.history)[-1000:]

# 1. the model has to beat the baselines, or it isn't worth running
pop = np.mean([recall_at_k([v for v in rec.popular.top(80) if v not in set(data.history[u])][:20], data.future[u]) for u in test_users])
cat = data.catalog.category
def by_taste(h):
    seen = set(h)
    return [v for c, _ in Counter(int(cat[x]) for x in h).most_common(2) for v in rec.popular.by_category[c] if v not in seen][:20]
taste = np.mean([recall_at_k(by_taste(data.history[u]), data.future[u]) for u in test_users])
model = np.mean([recall_at_k(rec.recommend(data.history[u]), data.future[u]) for u in test_users])
check("ranker beats 'most popular' by 2x+", model > 2 * pop, f"{model:.3f} vs {pop:.3f}")
check("ranker beats 'popular in your categories'", model > taste, f"{model:.3f} vs {taste:.3f}")

# 2. cold start: a brand-new user still gets a feed
cold = rec.recommend([])
check("new user gets 20 popular videos", cold == rec.popular.top(20) and len(cold) == 20)

# 3. never recommend what they already watched
leaks = sum(len(set(rec.recommend(data.history[u])) & set(data.history[u])) for u in test_users[:300])
check("no already-watched videos in the feed", leaks == 0, f"{leaks} repeats")

# 4. one creator never takes over the feed
worst = max(Counter(int(data.catalog.creator[v]) for v in rec.recommend(data.history[u])).most_common(1)[0][1] for u in test_users[:300])
check("at most 2 videos per creator in the top 20", worst <= 2, f"worst feed has {worst}")

# 5. same data, same feed: reproducible training
rec2 = FeedRecommender(data.catalog, data.history).train(data.history)
same = all(rec.recommend(data.history[u]) == rec2.recommend(data.history[u]) for u in test_users[:100])
check("training is reproducible", same)

print("ALL PASSED" if failed == 0 else f"{failed} FAILED")
sys.exit(1 if failed else 0)
