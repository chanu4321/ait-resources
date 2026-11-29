# Search ranking (ML system design)

Code for the video "Design Search Ranking". Product search on a synthetic Indian shopping app (kurtas, tiffins, chappals, mobile covers...) (6,000 products,
3,000 queries, 300,000 logged searches), in Python + numpy:

1. `search/bm25.py`: retrieval: an inverted index scored with BM25 (k1 = 1.2, b = 0.75), plus a synonym table
   ("chappal" → "slippers"); top 100 candidates
2. `search/features.py` + `search/ranker.py`: ranking: 5 features (one function for training and serving),
   a linear model trained on pairs (pairwise logistic loss, as in RankNet)
3. `search/logs.py` + `search/propensity.py`: click logs with position bias, and a 5% swap experiment that
   measures how much position alone matters; clicks are weighted by 1 / propensity (IPS)
4. `search/service.py`: the serving path + re-ranking (max 3 products per brand unless the query names one)

```
pip install numpy
python evaluate.py          # every number in the video, about 3 minutes
python tests/run_tests.py   # 10 tests, about 2 minutes
```

Measured (600 held-out queries, NDCG@10 against the true 0-3 grades):

| ranker | NDCG@10 |
|---|---|
| most popular match | 0.479 |
| BM25 | 0.943 |
| today's ranker (BM25 + best-seller boost) | 0.653 |
| trained on clicks, naive | 0.803 |
| trained on clicks + IPS (estimated propensities) | 0.984 |
| trained on clicks + IPS (true propensities) | 0.988 |
| skyline: trained on true grades | 0.988 |

The naive click model re-learns the best-seller boost (its sales weight is 1.02; with IPS it's -0.03): products
got clicked because they were on top, not because they were better. Queries in shoppers' own words: BM25 NDCG
0.574 as typed, 0.942 with the synonym table. Serving is about 4 ms per search (p95) on a laptop.
