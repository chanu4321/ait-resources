"""Error bars for evals (following Miller, "Adding Error Bars to Evals", 2024)."""
import numpy as np

Z95 = 1.96


def sem(scores):
    """Standard error of the mean score: how much the score would move if you
    drew a different set of questions."""
    s = np.asarray(scores, float)
    return s.std(ddof=1) / np.sqrt(len(s))


def clustered_sem(scores, groups):
    """Same, when questions come in groups that share a source (a help
    article): the groups, not the questions, are the independent draws."""
    s = np.asarray(scores, float)
    g = np.asarray(groups)
    resid = s - s.mean()
    sums = np.array([resid[g == k].sum() for k in np.unique(g)])
    n = len(s)
    return np.sqrt((sums ** 2).sum()) / n


# Compare two versions on the SAME questions: analyse the per-question
# difference, which cancels out how hard each question is.
def paired(a, b, groups=None):
    d = np.asarray(b, float) - np.asarray(a, float)
    se = clustered_sem(d, groups) if groups is not None else sem(d)
    return d.mean(), se


def unpaired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return b.mean() - a.mean(), np.sqrt(sem(a) ** 2 + sem(b) ** 2)


def ci(mean, se):
    return mean - Z95 * se, mean + Z95 * se


# Power analysis: questions needed to catch a true difference `delta`
# 80% of the time, at a 5% false-alarm rate.
def questions_needed(delta, sd_diff, z_alpha=Z95, z_power=0.84):
    return int(np.ceil(((z_alpha + z_power) * sd_diff / delta) ** 2))
