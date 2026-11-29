"""Prints every number the video quotes: python evaluate.py (about 3 minutes)."""
import time

import numpy as np

from search import logs
from search.bm25 import expand
from search.features import NAMES
from search.metrics import ndcg_at_k, recall
from search.pipeline import prepare
from search.ranker import PairwiseRanker, click_pairs, label_pairs
from search.service import SearchService

t0 = time.time()
P = prepare()
store, cat, truth, test = P["store"], P["catalog"], P["truth"], P["test"]
print(f"store: {len(store.titles)} products, {len(store.queries)} queries "
      f"({len(P['train'])} train, {len(test)} test)")
syn = [q for q in test if store.queries[q] != expand(store.queries[q])]


def ndcg(score, queries=test):
    out = []
    for q in queries:
        cands, X, g = cat[q]
        out.append(ndcg_at_k(g[np.argsort(-score(X), kind="stable")],
                             truth[q]))
    return np.mean(out)


print("\n== retrieval: top 100 by BM25, share of exact matches found ==")
raw = [recall(P["index"].search(store.queries[q])[0], truth[q]) for q in syn]
exp = [recall(cat[q][0], truth[q]) for q in syn]
print(f"queries using shoppers' words ({len(syn)} of {len(test)} test):")
print(f"  as typed {np.mean(raw):.3f}   with synonyms {np.mean(exp):.3f}")
print(f"all test queries, with synonyms: "
      f"{np.mean([recall(cat[q][0], truth[q]) for q in test]):.3f}")

print("\n== the logs (today's ranker: BM25 + best-seller boost) ==")
S = P["sessions"]
ctr = logs.ctr_by_position(P["normal"])
print("click rate by position:", " ".join(f"{c:.3f}" for c in ctr))
print(f"#1 gets {ctr[0] / ctr[1]:.1f}x the clicks of #2")
n_swap = sum(1 for s in S if s["swap_k"])
print(f"swap experiment: {n_swap} of {len(S)} searches "
      f"({n_swap / len(S):.1%})")
true_p = logs.examined(np.arange(1, 11))
print("propensity, estimated:", " ".join(f"{p:.2f}" for p in P["propensity"]))
print("propensity, true:     ", " ".join(f"{p:.2f}" for p in true_p))

wrong = [cat[q][2][np.argsort(-logs.production_scores(cat[q][1]),
                              kind="stable")[0]] == 0 for q in test]
print(f"today's #1 is the wrong kind of product: {np.mean(wrong):.1%} "
      f"of test queries")
q = store.queries.index(["backpack", "blue"])
top = cat[q][0][np.argsort(-logs.production_scores(cat[q][1]),
                           kind="stable")[0]]
print(f"e.g. '{' '.join(store.queries[q])}' -> "
      f"'{' '.join(store.titles[top])}' ({store.sales[top]} sold, more than "
      f"{(store.sales < store.sales[top]).mean():.0%} of products)")

print("\n== ranking: NDCG@10 on held-out queries (true grades) ==")
models = {}
rows = [("most popular match", lambda X: X[:, 3]),
        ("BM25", lambda X: X[:, 0]),
        ("today's ranker", logs.production_scores)]
for name, prop in [("clicks, naive", None),
                   ("clicks + IPS (estimated)", P["propensity"]),
                   ("clicks + IPS (true propensity)", true_p)]:
    models[name] = PairwiseRanker().fit(*click_pairs(P["normal"], cat, prop))
    rows.append((name, models[name].score))
models["skyline"] = PairwiseRanker().fit(*label_pairs(P["train"], cat))
rows.append(("skyline: trained on true grades", models["skyline"].score))
for name, f in rows:
    print(f"  {name:32s} {ndcg(f):.3f}")
print(f"BM25 on shoppers'-word queries: as typed "
      f"{np.mean([ndcg_at_k(truth[q][P['index'].search(store.queries[q])[0]], truth[q]) for q in syn]):.3f}"
      f"  with synonyms {ndcg(lambda X: X[:, 0], syn):.3f}")

print("\nlearned weights (standardised features):")
print("  " + " ".join(f"{n:>10s}" for n in NAMES))
for name in ("clicks, naive", "clicks + IPS (estimated)", "skyline"):
    print("  " + " ".join(f"{w:10.2f}" for w in models[name].w), " ", name)

print("\n== serving ==")
svc = SearchService(store, P["index"], models["clicks + IPS (estimated)"])
times = []
for q in test[:300]:
    t = time.perf_counter()
    svc.search(store.queries[q])
    times.append((time.perf_counter() - t) * 1000)
print(f"p95 per search: {np.percentile(times, 95):.1f} ms (laptop, one core)")
rr = []
for q in test:
    words = expand(store.queries[q])
    cands, X, _ = cat[q]
    ranked = [cands[i] for i in np.argsort(-svc.ranker.score(X), kind="stable")]
    rr.append(ndcg_at_k(truth[q][svc.rerank(ranked, words)], truth[q]))
print(f"NDCG@10 after the brand rule (max 3 per brand): {np.mean(rr):.3f}")
print(f"\ntook {time.time() - t0:.0f} s")
