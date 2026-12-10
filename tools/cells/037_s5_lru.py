# ==========================================================================
#  Stage 5.2 - LRU cache: a dictionary married to a doubly linked list
# ==========================================================================
# Node 0 is the head sentinel (newest), node 1 the tail sentinel (oldest).  The list lives in four
# parallel int lists - prev, next, key, val - so a node is an index, not an object, and unlinking
# costs four writes instead of a scan for the predecessor.
def lru_new(capacity, move_on_get=True):
    """Θ(1) get / put / evict.  move_on_get=False turns the same code into a FIFO queue."""
    return {"cap": capacity, "map": {}, "key": [None, None], "val": [None, None],
            "prev": [0, 0], "next": [1, 0], "move": move_on_get, "free": [],
            "hits": 0, "misses": 0, "evicts": 0}


def lru_unlink(c, i):
    p, nx = c["prev"][i], c["next"][i]
    c["next"][p] = nx
    c["prev"][nx] = p


def lru_push_front(c, i):
    nx = c["next"][0]
    c["next"][0], c["prev"][i] = i, 0
    c["next"][i], c["prev"][nx] = nx, i


def lru_get(c, key):
    """(value, hit).  A hit unlinks the node and re-links it in front of the head sentinel."""
    i = c["map"].get(key)
    if i is None:
        c["misses"] += 1
        return None, False
    if c["move"]:
        lru_unlink(c, i)
        lru_push_front(c, i)
    c["hits"] += 1
    return c["val"][i], True


def lru_put(c, key, val):
    """Θ(1) expected: insert in front, and when full evict the node just before the tail sentinel."""
    m = c["map"]
    i = m.get(key)
    if i is not None:
        c["val"][i] = val
        if c["move"]:
            lru_unlink(c, i)
            lru_push_front(c, i)
        return
    if len(m) >= c["cap"]:
        i = c["prev"][1]                       # the least recently used entry
        lru_unlink(c, i)
        del m[c["key"][i]]
        c["evicts"] += 1                       # the slot is reused, so the memory stays Θ(capacity)
    elif c["free"]:
        i = c["free"].pop()
    else:
        i = len(c["val"])
        c["key"].append(None)
        c["val"].append(None)
        c["prev"].append(0)
        c["next"].append(0)
    c["key"][i], c["val"][i] = key, val
    m[key] = i
    lru_push_front(c, i)


def lru_items(c):
    """The entries from newest to oldest - what `get` order must produce."""
    out, i = [], c["next"][0]
    while i != 1:
        out.append((c["key"][i], c["val"][i]))
        i = c["next"][i]
    return out


# ---- the same cache with random eviction, to show that the *policy* matters, not just the capacity --
def rnd_new(capacity):
    return {"cap": capacity, "where": {}, "keys": [], "val": [],
            "hits": 0, "misses": 0, "evicts": 0}


def rnd_get(c, key):
    i = c["where"].get(key)
    if i is None:
        c["misses"] += 1
        return None, False
    c["hits"] += 1
    return c["val"][i], True


def rnd_put(c, key, val):
    w = c["where"]
    i = w.get(key)
    if i is not None:
        c["val"][i] = val
        return
    if len(w) >= c["cap"]:
        j = random.randrange(len(c["keys"]))   # a uniformly random victim, swapped out in Θ(1)
        dead = c["keys"][j]
        del w[dead]
        last, last_val = c["keys"].pop(), c["val"].pop()
        if j < len(c["keys"]):
            c["keys"][j], c["val"][j] = last, last_val
            w[last] = j
        c["evicts"] += 1
    w[key] = len(c["keys"])
    c["keys"].append(key)
    c["val"].append(val)


# ---- the naive version: recency order kept in a plain list, so every hit scans it (Θ(capacity)) ----
def list_new(capacity):
    return {"cap": capacity, "pairs": [], "hits": 0, "misses": 0, "evicts": 0}


def list_get(c, key):
    pairs = c["pairs"]
    for i, (k, v) in enumerate(pairs):
        if k == key:
            pairs.pop(i)                       # Θ(capacity): find the predecessor by scanning,
            pairs.insert(0, (k, v))            # then shift the whole list by one
            c["hits"] += 1
            return v, True
    c["misses"] += 1
    return None, False


def list_put(c, key, val):
    pairs = c["pairs"]
    for i, (k, _) in enumerate(pairs):
        if k == key:
            pairs.pop(i)
            pairs.insert(0, (k, val))
            return
    if len(pairs) >= c["cap"]:
        pairs.pop()                            # the oldest is the last element: Θ(1)
        c["evicts"] += 1
    pairs.insert(0, (key, val))


# ==========================================================================
#  Stage 5.2 - the experiment: what a cache is worth, and why the list must be doubly linked
# ==========================================================================
def run_cache(make, get, put, capacity, stream):
    """Replay a request stream through one cache implementation."""
    c = make(capacity)
    for k in stream:
        value, hit = get(c, k)
        if not hit:
            put(c, k, k)                       # a miss: recompute (the payload is irrelevant here)
    return c


def stage5_lru(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 52)

    # ---- a 3-entry demo, so the recency order is visible ----
    demo = lru_new(3)
    for k in ("a", "b", "c"):
        lru_get(demo, k)
        lru_put(demo, k, k)
    print(f"LRU(3): after put a, b, c the order newest→oldest is {[k for k, _ in lru_items(demo)]}")
    lru_get(demo, "a")
    print(f"        after get a: {[k for k, _ in lru_items(demo)]} (a moved to the front)")
    lru_get(demo, "zzz")
    lru_put(demo, "d", "d")
    print(f"        after a miss and put d: {[k for k, _ in lru_items(demo)]} - b was evicted "
          f"({demo['evicts']} evictions, {demo['hits']} hits, {demo['misses']} misses)\n")

    # ---- the workload: requests for listing pages, popularity ∝ 1/rank^0.9 (a Zipf law) ----
    n_keys = min(int(cap(50_000, ctx["n"], floor=1_000)), len(listings))
    n_req = int(cap(100_000, ctx["n"], floor=2_000))
    keys = listings["listing_id"].to_numpy()[:n_keys]
    weight = 1.0 / np.arange(1, n_keys + 1) ** 0.9
    stream = keys[rng.choice(n_keys, size=n_req, p=weight / weight.sum())]
    n_distinct = int(np.unique(stream).size)

    # ---- what a miss really costs: rebuild one page from the frame (index lookup + formatting) ----
    idx = listings.set_index("listing_id")
    sample = [int(k) for k in keys[:20]]

    def render(lid):
        r = idx.loc[lid]
        return (f"{r['address']} · {r['type']}, {r['rooms']} rooms, {r['area']} m², "
                f"{r['price']:,.0f} USD")

    _, t_render_all = median_time(lambda: [render(k) for k in sample], repeat=3)
    t_render = t_render_all / len(sample)
    _, t_render_all = median_time(lambda: [render(k) for k in sample], repeat=3)
    t_render = t_render_all / len(sample)
    print(f"a cache miss costs {fmt_s(t_render)} - one index lookup of a row plus the page "
          f"formatting; the stream is {n_req:,} requests over {n_distinct:,} different listings, "
          f"the most popular page is asked {int(np.bincount(stream, minlength=1).max()):,}×\n")

    # ---- hit rate of three policies at four capacities, on one and the same stream ----
    policies = (("LRU", lru_new, lru_get, lru_put),
                ("FIFO", lambda c: lru_new(c, move_on_get=False), lru_get, lru_put),
                ("random", rnd_new, rnd_get, rnd_put))
    caps = [c for c in (100, 1_000, 5_000, 20_000) if c < n_keys] or [max(10, n_keys // 2)]
    rows = []
    for capacity in caps:
        for name, make, get, put in policies:
            c, t_sim = timed(run_cache, make, get, put, capacity, stream)
            rows.append({"capacity": capacity, "policy": name,
                         "hit rate": c["hits"] / n_req, "evictions": c["evicts"],
                         "µs per request": t_sim / n_req * 1e6})
    rdf = pd.DataFrame(rows)
    hdf = rdf.pivot(index="capacity", columns="policy", values="hit rate")[["LRU", "FIFO", "random"]]
    table((hdf * 100).round(1), index=True,
          caption="Stage 5: hit rate (%), three eviction policies on one request stream:")
    saved_req = (hdf["LRU"].iloc[-1] - hdf["random"].iloc[-1]) * n_req
    print(f"at capacity {caps[-1]:,} LRU serves {hdf['LRU'].iloc[-1]:.1%} of the requests, FIFO "
          f"{hdf['FIFO'].iloc[-1]:.1%} and random eviction {hdf['random'].iloc[-1]:.1%} - the same "
          f"dictionary, the same Θ(1) operations, only a different answer to \"whom do I throw out\"")
    print(f"LRU avoids {saved_req:,.0f} recomputations compared with random eviction = "
          f"{saved_req * t_render:,.2f} s of work, and the replay itself costs "
          f"{rdf[rdf['policy'] == 'LRU']['µs per request'].iloc[-1]:.2f} µs per request\n")
    record("5", "LRU cache (hash + dll)", f"capacity {caps[-1]:,}, {n_req:,} requests",
           "Θ(1) get / put / evict",
           f"hit rate {hdf['LRU'].iloc[-1]:.1%} vs {hdf['random'].iloc[-1]:.1%} random eviction; "
           f"{saved_req:,.0f} recomputations of {fmt_s(t_render)} saved")

    # ---- why the list must be doubly linked: the same job with a scanned list is Θ(capacity) ----
    warm = run_cache(lru_new, lru_get, lru_put, caps[-1], stream)
    hot = [int(k) for k in stream[:2_000]]
    _, t_get = timed(lambda: [lru_get(warm, k) for k in hot])
    _, t_put = timed(lambda: [lru_put(warm, k, k) for k in hot])
    ops = []
    for capacity in caps:
        lc = run_cache(list_new, list_get, list_put, capacity, stream)
        _, t_scan = timed(lambda: [list_get(lc, k) for k in hot])
        ops.append({"capacity": capacity, "LRU get (µs)": t_get / len(hot) * 1e6,
                    "LRU put (µs)": t_put / len(hot) * 1e6,
                    "list get (µs)": t_scan / len(hot) * 1e6})
    odf = pd.DataFrame(ops).set_index("capacity")
    table(odf.round(3), index=True,
          caption="Stage 5: one operation on a hit - LRU vs a list whose recency order is scanned:")
    print(f"the LRU get is flat ({odf['LRU get (µs)'].iloc[0]:.2f} → {odf['LRU get (µs)'].iloc[-1]:.2f} µs) "
          f"because it rewrites four pointers, while scanning the list grows "
          f"{odf['list get (µs)'].iloc[-1] / odf['list get (µs)'].iloc[0]:.1f}× between "
          f"{caps[0]:,} and {caps[-1]:,} entries - Stage 1's Θ(n) trap, one layer up\n")
    record("5", "LRU vs scanned list", f"one hit at capacity {caps[-1]:,}", "Θ(1) vs Θ(capacity)",
           f"{odf['LRU get (µs)'].iloc[-1]:.2f} µs vs {odf['list get (µs)'].iloc[-1]:.2f} µs")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, style in (("LRU", "o-"), ("FIFO", "s--"), ("random", "^:")):
        ax[0].semilogx(hdf.index, hdf[name] * 100, style, label=name)
    ax[0].set_xlabel("cache capacity, entries"); ax[0].set_ylabel("hit rate, %")
    ax[0].set_title("the eviction policy decides the hit rate"); ax[0].legend()
    ax[1].loglog(odf.index, odf["LRU get (µs)"], "o-", label="LRU: dict + doubly linked list")
    ax[1].loglog(odf.index, odf["list get (µs)"], "s-", label="list scanned for the predecessor")
    ax[1].set_xlabel("cache capacity, entries"); ax[1].set_ylabel("time per hit, µs")
    ax[1].set_title("why doubly linked: Θ(1) vs Θ(capacity)"); ax[1].legend(fontsize=8)
    save_plot(fig, "stage5_lru.png")
    return {"hit": hdf, "ops": odf, "t_render": t_render, "requests": n_req,
            "distinct": n_distinct, "caps": caps, "saved": saved_req}


