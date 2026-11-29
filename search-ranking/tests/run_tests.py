"""Plain-Python tests: python tests/run_tests.py (about 2 minutes)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from search import logs                                        # noqa: E402
from search.bm25 import BM25, expand                           # noqa: E402
from search.data import BRANDS                                 # noqa: E402
from search.metrics import ndcg_at_k                           # noqa: E402
from search.pipeline import prepare                            # noqa: E402
from search.ranker import PairwiseRanker, click_pairs          # noqa: E402
from search.service import SearchService                       # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    failed += 0 if ok else 1


# 1. BM25: a word repeated 10 times is not worth 10 times as much
idx = BM25([["mouse"], ["mouse"] * 10, ["lamp"], ["lamp", "desk"]])
s = idx.scores(["mouse"])
check("BM25 saturates repeated words", s[1] < 2 * s[0], f"{s[1]:.2f} vs {s[0]:.2f}")
check("BM25 only scores documents with a query word", set(s) == {0, 1})

# 2. shoppers' words reach the sellers' words
check("'chappal' searches for slippers", expand(["rubber", "chappal"]) == ["rubber", "slippers"])

P = prepare()
cat, truth, test = P["catalog"], P["truth"], P["test"]


def ndcg(score):
    return np.mean([ndcg_at_k(cat[q][2][np.argsort(-score(cat[q][1]), kind="stable")], truth[q]) for q in test])


# 3. the swap experiment recovers how much position alone matters
true_p = logs.examined(np.arange(1, 11))
err = np.abs(P["propensity"][1:5] - true_p[1:5]).max()
check("propensity estimate within 0.03 for positions 2-5", err < 0.03, f"max error {err:.3f}")

# 4. the story: naive click training loses to plain BM25, IPS beats it
naive = PairwiseRanker().fit(*click_pairs(P["normal"], cat))
ips = PairwiseRanker().fit(*click_pairs(P["normal"], cat, P["propensity"]))
b, n, i = ndcg(lambda X: X[:, 0]), ndcg(naive.score), ndcg(ips.score)
check("naive click model is worse than BM25", n < b, f"{n:.3f} vs {b:.3f}")
check("IPS click model beats BM25", i > b, f"{i:.3f} vs {b:.3f}")
check("IPS unlearns the best-seller boost", ips.w[3] < 0.2 < naive.w[3],
      f"sales weight {naive.w[3]:.2f} -> {ips.w[3]:.2f}")

# 5. serving: never empty, max 3 per brand, reproducible
svc = SearchService(P["store"], P["index"], ips)
check("unknown words still return 10 results", len(svc.search(["xyzzy"])) == 10)
no_brand = [q for q in test[:200] if not set(P["store"].queries[q]) & set(BRANDS)]
worst = max(np.bincount(P["store"].brand[svc.search(P["store"].queries[q])]).max() for q in no_brand)
check("at most 3 products per brand when no brand is asked", worst <= 3, f"worst {worst}")
ips2 = PairwiseRanker().fit(*click_pairs(P["normal"], cat, P["propensity"]))
check("training is reproducible", np.allclose(ips.w, ips2.w))

print("ALL PASSED" if failed == 0 else f"{failed} FAILED")
sys.exit(1 if failed else 0)
