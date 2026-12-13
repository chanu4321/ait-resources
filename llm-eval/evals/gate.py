"""The release gate: decide from the error bar, not the headline number."""
from .stats import ci


# ship:   the whole 95% interval is above zero (a real improvement)
# block:  the whole interval is below -margin (a real regression)
# unsure: the interval straddles zero: collect more questions
def decide(mean_diff, se, margin=0.0):
    lo, hi = ci(mean_diff, se)
    if lo > 0:
        return "ship"
    if hi < -margin:
        return "block"
    return "unsure"
