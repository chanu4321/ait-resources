# LLM evaluation pipeline (ML system design)

Code for the video "Design an LLM Evaluation Pipeline". A support assistant for a food-delivery app is evaluated
the naive way ("100 questions, higher score wins") and the pipeline way. The assistant, its answers and the LLM
judge are a **seeded simulation** (no real LLM is called), so the true quality of every prompt is known and every
number reproduces. Python + numpy.

- `evals/universe.py`: the question universe (difficulty, 10 questions per help article) and versions of the assistant
- `evals/graders.py`: code graders (order number cited, refund within policy, no phone numbers or emails)
- `evals/judge.py`: a pairwise LLM judge with GPT-4's measured position bias (Zheng et al. 2023), and the
  judge-both-orders fix
- `evals/stats.py`: standard errors, clustered standard errors, paired differences, power analysis
  (after Miller, "Adding Error Bars to Evals", 2024)
- `evals/gate.py`: the release gate: ship / unsure / block from the 95% interval

```
pip install numpy
python evaluate.py          # every number in the video, a few seconds
python tests/run_tests.py   # 11 tests
```

Measured (true gain of the better prompt: +3.1 points on a 69.8% baseline):

| | ships the better prompt | ships an identical one | ships a worse one |
|---|---|---|---|
| naive: 100 questions, higher score wins | 69% | 46% | 23% |
| pipeline: 520 questions, paired, 5 answers each, clustered error bars, gate | 85.6% | 4.1% | 0.0% (blocked 86.2%) |

Same prompt run twice on 100 questions: scores differ by 4+ points 49% of the time. Questions needed to catch a
3-point gain 80% of the time: 6,603 unpaired, 1,817 paired, 513 paired with 5 answers each. A judge that favours
the first answer the way GPT-4 did makes the new version "win" 62.7% of comparisons between equally good answers;
judging both orders brings it to 32.5% wins, 32.8% losses, 34.8% ties.
