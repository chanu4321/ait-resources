"""A simulated support assistant and its eval questions.

No real LLM is called: the point is the *measurement*, so the assistant is a
seeded simulation whose true quality we know. Each question has a difficulty;
questions come in groups that share a help article (so they are not
independent); each version of the assistant has a skill. A version answers a
question correctly with probability sigmoid(skill - difficulty - article),
and every answer is a fresh random draw, like an LLM sampled at temperature > 0.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Questions:
    difficulty: np.ndarray   # per question
    article: np.ndarray      # which help article each question comes from
    article_effect: np.ndarray

    def __len__(self):
        return len(self.difficulty)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sample_questions(n_articles, per_article, rng, spread=1.6, article_sd=1.0):
    """Draw an eval set from the 'question universe': n_articles help articles,
    per_article questions about each."""
    eff = rng.normal(0, article_sd, n_articles)
    art = np.repeat(np.arange(n_articles), per_article)
    diff = rng.normal(0, spread, len(art))
    return Questions(diff, art, eff)


def p_correct(skill, q):
    """True chance that a version with this skill answers each question right."""
    return sigmoid(skill - q.difficulty - q.article_effect[q.article])


def run(skill, q, rng, samples=1):
    """One eval run: each question answered `samples` times, graded 0/1.
    Returns the per-question score (the mean over its samples)."""
    p = p_correct(skill, q)
    return rng.binomial(samples, p) / samples


BASE_SKILL = 1.3   # today's prompt: about 70% correct on the universe
