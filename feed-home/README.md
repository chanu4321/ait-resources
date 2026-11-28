# Feed recommender (ML system design)

Code for the video "Design YouTube's Home Feed". Three stages on a synthetic video platform
(3,000 users, 2,000 videos, 300 creators):

1. `recsys/candidates.py`: retrieval: co-visitation ("people who watched this also watched") + popular in your categories + popular overall, ~260 candidates
2. `recsys/features.py` + `recsys/ranker.py`: ranking: 7 features, logistic regression in numpy (one feature function for training and serving); `recsys/trees.py`: the gradient-boosted-trees comparison
3. `recsys/rerank.py`: re-ranking: max 2 videos per creator

```
pip install numpy
python evaluate.py          # compares 5 systems on recall@20 / NDCG@20
python tests/run_tests.py   # 6 tests
```

Measured (1,000 held-out users, next 5 watches):

| system | recall@20 | NDCG@20 | top creator's share of the feed |
|---|---|---|---|
| most popular overall | 0.059 | 0.038 | 0.10 |
| popular in your categories | 0.158 | 0.113 | 0.14 |
| co-visitation only | 0.111 | 0.088 | 0.15 |
| retrieve + ranker | 0.174 | 0.130 | 0.14 |
| + diversity re-rank | 0.169 | 0.128 | 0.10 |

| retrieve + boosted trees (`recsys/trees.py`) | 0.168 | 0.124 | 0.15 |

Retrieval keeps 53% of the next watches in its ~260 candidates: the ceiling for ranking. Swapping the
logistic ranker for gradient-boosted trees (`recsys/trees.py`, plain numpy, 150 depth-2 trees) gave 0.168, no
better: the limit here is features and data, not the model. Serving time (p95 per request, printed by
`evaluate.py`) is about 2 ms on a laptop and depends on your machine.
`evaluate.py` takes about 2-3 minutes: training the boosted trees is most of it.
