"""A synthetic online store: products, search queries, and the true relevance of
every product to every query (what a human judge would say, graded 0-3).

Everything is seeded, so every number in the video reproduces.
"""
from dataclasses import dataclass

import numpy as np

# product type -> (the word sellers put in titles, words shoppers also use)
TYPES = {
    "cover": ("cover", ["case"]),                  # mobile cover
    "earphones": ("earphones", ["earbuds", "headphones"]),
    "charger": ("charger", ["adapter"]),
    "bottle": ("bottle", ["flask"]),
    "tiffin": ("tiffin", ["lunchbox"]),
    "cooker": ("cooker", []),                      # pressure cooker
    "kurta": ("kurta", []),
    "saree": ("saree", ["sari"]),
    "slippers": ("slippers", ["chappal", "flipflops"]),
    "backpack": ("backpack", ["schoolbag", "rucksack"]),
    "umbrella": ("umbrella", ["chhatri"]),
    "shoes": ("shoes", ["sneakers"]),
}
MODIFIERS = {
    "cover": ["phone", "silicone", "leather", "transparent", "flip"],
    "earphones": ["wireless", "bluetooth", "gaming", "wired", "neckband"],
    "charger": ["fast", "usb", "typec", "car", "mobile"],
    "bottle": ["steel", "insulated", "kids", "copper", "plastic"],
    "tiffin": ["steel", "insulated", "kids", "office", "leakproof"],
    "cooker": ["steel", "aluminium", "induction", "anodised", "mini"],
    "kurta": ["cotton", "silk", "printed", "festive", "chikankari"],
    "saree": ["silk", "cotton", "banarasi", "printed", "party"],
    "slippers": ["rubber", "leather", "kids", "bathroom", "casual"],
    "backpack": ["laptop", "school", "travel", "waterproof", "college"],
    "umbrella": ["foldable", "large", "kids", "windproof", "automatic"],
    "shoes": ["running", "sports", "school", "leather", "casual"],
}
COLORS = ["black", "white", "red", "blue", "green", "grey", "pink", "brown"]
BRANDS = ["acme", "nova", "zenit", "orbit", "pulse", "vertex", "aurora",
          "kestrel", "lumen", "summit", "fable", "harbor", "pixel", "quartz",
          "ridge", "tundra", "vivid", "willow", "cobalt", "ember"]
FILLER = ["new", "premium", "quality", "best", "sale", "gift", "pro", "combo",
          "value", "original", "durable", "lightweight"]


@dataclass
class Store:
    titles: list          # product title as a list of words
    ptype: np.ndarray     # product type (index into TYPE_NAMES)
    brand: np.ndarray
    color: np.ndarray
    mods: list            # set of modifier words the product really has
    sales: np.ndarray     # units sold so far: heavy tailed
    rating: np.ndarray    # 1-5 stars
    queries: list         # each query: list of words
    intents: list         # what the shopper meant: dict(type, mod, brand, color)
    freq: np.ndarray      # how often each query is searched (sums to 1)


TYPE_NAMES = list(TYPES)


def grade(store, q, p):
    """True relevance, 0-3, the way a human judge would grade it.

    3 = the right kind of product with everything the query asked for
    2 = the right kind of product, missing one detail
    1 = the right kind of product, missing more
    0 = the wrong kind of product
    """
    it = store.intents[q]
    if store.ptype[p] != it["type"]:
        return 0
    asked = [k for k in ("mod", "brand", "color") if it[k] is not None]
    miss = sum(1 for k in asked if not _has(store, p, k, it[k]))
    return 3 if miss == 0 else 2 if miss == 1 else 1


def grades(store, q):
    """grade() for every product at once (numpy), same rules."""
    it = store.intents[q]
    miss = np.zeros(len(store.ptype), int)
    if it["mod"] is not None:
        miss += np.array([it["mod"] not in m for m in store.mods])
    if it["brand"] is not None:
        miss += store.brand != it["brand"]
    if it["color"] is not None:
        miss += store.color != it["color"]
    g = np.where(miss == 0, 3, np.where(miss == 1, 2, 1))
    return np.where(store.ptype == it["type"], g, 0)


def _has(store, p, k, v):
    if k == "mod":
        return v in store.mods[p]
    return (store.brand if k == "brand" else store.color)[p] == v


def generate(n_products=6000, n_queries=3000, seed=7):
    rng = np.random.default_rng(seed)
    titles, ptype, brand, color, mods = [], [], [], [], []
    for _ in range(n_products):
        t = int(rng.integers(len(TYPE_NAMES)))
        name = TYPE_NAMES[t]
        b, c = int(rng.integers(len(BRANDS))), int(rng.integers(len(COLORS)))
        k = int(rng.integers(1, 3))
        m = list(rng.choice(MODIFIERS[name], size=k, replace=False))
        fill = list(rng.choice(FILLER, size=int(rng.integers(0, 4)),
                               replace=False))
        title = [BRANDS[b], *m, TYPES[name][0], COLORS[c], *fill]
        if rng.random() < 0.3:          # accessories name what they fit:
            other = TYPE_NAMES[int(rng.integers(len(TYPE_NAMES)))]
            if other != name:           # "cover for earphones"
                title += ["for", TYPES[other][0]]
        if rng.random() < 0.1:          # keyword stuffing
            title += list(rng.choice(MODIFIERS[name], size=2))
        titles.append(title)
        ptype.append(t)
        brand.append(b)
        color.append(c)
        mods.append(set(m))
    sales = np.floor(rng.lognormal(3.0, 1.6, n_products)).astype(int)
    rating = np.clip(rng.normal(4.1, 0.5, n_products), 1, 5).round(1)

    queries, intents, seen = [], [], set()
    while len(queries) < n_queries:
        t = int(rng.integers(len(TYPE_NAMES)))
        name = TYPE_NAMES[t]
        word, syns = TYPES[name]
        noun = word
        if syns and rng.random() < 0.3:                 # shoppers' own words
            noun = syns[int(rng.integers(len(syns)))]
        it = {"type": t, "mod": None, "brand": None, "color": None}
        if rng.random() < 0.7:
            it["mod"] = str(rng.choice(MODIFIERS[name]))
        if rng.random() < 0.5:
            it["brand"] = int(rng.integers(len(BRANDS)))
        if rng.random() < 0.5:
            it["color"] = int(rng.integers(len(COLORS)))
        words = ([BRANDS[it["brand"]]] if it["brand"] is not None else []) \
            + ([it["mod"]] if it["mod"] else []) + [noun] \
            + ([COLORS[it["color"]]] if it["color"] is not None else [])
        key = tuple(words)
        if key in seen:
            continue
        seen.add(key)
        queries.append(words)
        intents.append(it)
    # a few queries are searched a lot, most are rare: Zipf-like
    freq = 1.0 / np.arange(1, n_queries + 1) ** 0.9
    freq = freq[rng.permutation(n_queries)]
    freq /= freq.sum()
    return Store(titles, np.array(ptype), np.array(brand), np.array(color),
                 mods, sales, rating, queries, intents, freq)
