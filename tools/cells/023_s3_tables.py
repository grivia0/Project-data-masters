# ==========================================================================
#  Stage 3.2 - two hand-written hash tables: separate chaining and open addressing
# ==========================================================================
# --- separate chaining: an array of buckets, each bucket a Python list of (key, value) ---
def chain_new(m):
    return {"m": m, "buckets": [[] for _ in range(m)], "n": 0, "collisions": 0}


def chain_put(ht, key, val, hash_fn=poly_hash):
    """Insert or update; returns the number of slot comparisons (0 for an empty bucket)."""
    b = ht["buckets"][hash_fn(key) % ht["m"]]
    for i, (k, _) in enumerate(b):
        if k == key:
            b[i] = (key, val)
            return i + 1
    if b:
        ht["collisions"] += 1
    b.append((key, val))
    ht["n"] += 1
    return len(b)


def chain_get(ht, key, hash_fn=poly_hash):
    """Return (value, probes); probes = keys of the chain that were compared."""
    b = ht["buckets"][hash_fn(key) % ht["m"]]
    for i, (k, v) in enumerate(b):
        if k == key:
            return v, i + 1
    return None, len(b)


def chain_del(ht, key, hash_fn=poly_hash):
    b = ht["buckets"][hash_fn(key) % ht["m"]]
    for i, (k, _) in enumerate(b):
        if k == key:
            b.pop(i)                       # pop from the middle of a list is Θ(len(bucket)) = Θ(1 + α)
            ht["n"] -= 1
            return True
    return False


# --- open addressing: one array of slots, the probe sequence decides where to go on a collision ---
TOMB = object()                            # a tombstone: was occupied, deleted, the probe must not stop


def oa_new(m, kind="linear"):
    assert m & (m - 1) == 0, "m must be a power of two"
    return {"m": m, "kind": kind, "keys": [None] * m, "vals": [None] * m, "n": 0, "tombs": 0}


def oa_slot(h, i, m, kind):
    if kind == "linear":
        return (h + i) % m
    if kind == "quadratic":
        return (h + i * (i + 1) // 2) % m          # triangular numbers: hits every slot for m = 2^k
    return (h + i * odd_step(h, m)) % m            # double hashing


def odd_step(h, m):
    return ((h >> 20) % (m // 2)) * 2 + 1          # odd -> coprime with m = 2^k


def oa_put(ht, key, val, hash_fn=poly_hash):
    m, keys, vals, kind = ht["m"], ht["keys"], ht["vals"], ht["kind"]
    h = hash_fn(key)
    tomb = None
    for i in range(m):
        j = oa_slot(h, i, m, kind)
        k = keys[j]
        if k is None:                              # empty: the key is not in the table
            t = j if tomb is None else tomb
            keys[t], vals[t] = key, val
            ht["n"] += 1
            if tomb is not None:
                ht["tombs"] -= 1
            return i + 1
        if k is TOMB:
            if tomb is None:
                tomb = j
        elif k == key:
            vals[j] = val
            return i + 1
    return -1                                      # the table is full


def oa_get(ht, key, hash_fn=poly_hash):
    m, keys, kind = ht["m"], ht["keys"], ht["kind"]
    h = hash_fn(key)
    for i in range(m):
        j = oa_slot(h, i, m, kind)
        k = keys[j]
        if k is None:
            return None, i + 1
        if k is not TOMB and k == key:
            return ht["vals"][j], i + 1
    return None, m


def oa_del(ht, key, hash_fn=poly_hash):
    """Delete = write a tombstone: the slot is unusable for inserts of new keys but the probe
    sequence of the following keys must not be cut, otherwise they become unreachable."""
    m, keys, kind = ht["m"], ht["keys"], ht["kind"]
    h = hash_fn(key)
    for i in range(m):
        j = oa_slot(h, i, m, kind)
        k = keys[j]
        if k is None:
            return False
        if k is not TOMB and k == key:
            keys[j] = TOMB
            ht["tombs"] += 1
            ht["n"] -= 1
            return True
    return False
