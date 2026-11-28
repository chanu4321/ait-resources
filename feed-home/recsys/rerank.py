"""Stage 3, re-ranking: business rules on top of the model. Here: no creator fills the feed."""


def diversify(ranked, creator, k=20, max_per_creator=2):
    out, per, overflow = [], {}, []
    for v in ranked:
        c = int(creator[v])
        if per.get(c, 0) < max_per_creator:
            out.append(v)
            per[c] = per.get(c, 0) + 1
        else:
            overflow.append(v)
        if len(out) == k:
            return out
    return (out + overflow)[:k]
