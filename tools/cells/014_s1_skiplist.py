# ==========================================================================
#  Stage 1.4 - skip list: listings sorted by date, nodes are dictionaries
# ==========================================================================
SKIP_P = 0.5              # promotion probability of one level
SKIP_MAX_LEVEL = 32        # 2^32 nodes -> enough for any data set of the project


def skip_new(seed=SEED):
    """A skip list is a dict: head node, current number of levels, size, RNG."""
    return {"head": {"key": None, "val": None, "next": [None] * SKIP_MAX_LEVEL},
            "level": 1, "size": 0, "rng": random.Random(seed)}


def skip_random_level(rng):
    """Geometric distribution: level ℓ with probability p^(ℓ-1)·(1-p) -> E[level] = 2."""
    level = 1
    while rng.random() < SKIP_P and level < SKIP_MAX_LEVEL:
        level += 1
    return level


def skip_insert(sl, key, val):
    """Insert (key, val) keeping the keys sorted; returns the number of key comparisons."""
    update = [None] * SKIP_MAX_LEVEL          # rightmost node visited on every level
    x, steps = sl["head"], 0
    for i in range(sl["level"] - 1, -1, -1):
        nxt = x["next"][i]
        while nxt is not None:
            steps += 1                        # one key comparison per level step
            if nxt["key"] < key:
                x, nxt = nxt, nxt["next"][i]
            else:
                break
        update[i] = x
    level = skip_random_level(sl["rng"])
    if level > sl["level"]:                    # the new node becomes a new highest level
        for i in range(sl["level"], level):
            update[i] = sl["head"]
        sl["level"] = level
    node = {"key": key, "val": val, "next": [None] * level}
    for i in range(level):
        node["next"][i] = update[i]["next"][i]
        update[i]["next"][i] = node
    sl["size"] += 1
    return steps


def skip_search(sl, key):
    """Return (value, number of key comparisons).  Expected ≈ 2·log₂n + 1 comparisons."""
    x, steps = sl["head"], 0
    for i in range(sl["level"] - 1, -1, -1):
        nxt = x["next"][i]
        while nxt is not None:
            steps += 1                        # one key comparison per level step
            if nxt["key"] < key:
                x, nxt = nxt, nxt["next"][i]
            else:
                break
    x = x["next"][0]
    steps += 1                                # final equality test
    if x is not None and x["key"] == key:
        return x["val"], steps
    return None, steps


def skip_range(sl, lo, hi):
    """All (key, val) with lo <= key <= hi - Θ(log n + k)."""
    x, out = sl["head"], []
    for i in range(sl["level"] - 1, -1, -1):
        while x["next"][i] is not None and x["next"][i]["key"] < lo:
            x = x["next"][i]
    x = x["next"][0]
    while x is not None and x["key"] <= hi:
        out.append((x["key"], x["val"]))
        x = x["next"][0]
    return out


def skip_to_list(sl):
    out, x = [], sl["head"]["next"][0]
    while x is not None:
        out.append((x["key"], x["val"]))
        x = x["next"][0]
    return out


print("skip list: insert Θ(log n), search Θ(log n), range Θ(log n + k), memory Θ(n) expected")
