# ==========================================================================
#  Stage 5.4 - Indexed priority queue: the heap learns where every item lives
# ==========================================================================
# Items are (priority, key) tuples with a unique key; pos maps key -> index in the heap array.
# Swapping two entries now costs two extra dict writes, and in exchange any item can be reached
# directly: change a priority and sift once, instead of rebuilding the heap.
def ipq_new():
    return {"h": [], "pos": {}}


def ipq_swap(q, i, j):
    h = q["h"]
    h[i], h[j] = h[j], h[i]
    q["pos"][h[i][1]] = i
    q["pos"][h[j][1]] = j


def ipq_sift_up(q, i):
    h = q["h"]
    while i > 0:
        p = (i - 1) // 2
        if h[i] < h[p]:
            ipq_swap(q, i, p)
            i = p
        else:
            break
    return i


def ipq_sift_down(q, i):
    h, n = q["h"], len(q["h"])
    while True:
        left, right, small = 2 * i + 1, 2 * i + 2, i
        if left < n and h[left] < h[small]:
            small = left
        if right < n and h[right] < h[small]:
            small = right
        if small == i:
            return i
        ipq_swap(q, i, small)
        i = small


def ipq_push(q, item):
    q["h"].append(item)
    q["pos"][item[1]] = len(q["h"]) - 1
    return ipq_sift_up(q, len(q["h"]) - 1)


def ipq_build(items):
    """Floyd's Θ(n) build, plus one pass to fill the index."""
    q = {"h": list(items), "pos": {}}
    for i, item in enumerate(q["h"]):
        q["pos"][item[1]] = i
    for i in range(len(q["h"]) // 2 - 1, -1, -1):
        ipq_sift_down(q, i)
    return q


def ipq_peek(q):
    return q["h"][0] if q["h"] else None


def ipq_pop(q):
    h = q["h"]
    top = h[0]
    last = h.pop()
    del q["pos"][top[1]]
    if h:
        h[0] = last
        q["pos"][last[1]] = 0
        ipq_sift_down(q, 0)
    return top


def ipq_update(q, item):
    """Θ(log n): the dictionary hands us the position, so exactly one sift is needed."""
    i = q["pos"][item[1]]
    q["h"][i] = item
    j = ipq_sift_down(q, i)
    if j == i:
        ipq_sift_up(q, i)


def ipq_scan_update(q, item):
    """The same change without the index: find the key by scanning the array, Θ(n), then sift."""
    h = q["h"]
    i = 0
    for i, it in enumerate(h):
        if it[1] == item[1]:
            break
    h[i] = item
    j = ipq_sift_down(q, i)
    if j == i:
        ipq_sift_up(q, i)


def ipq_remove(q, key):
    """Θ(log n) deletion of an arbitrary item - what a plain heap cannot do at all."""
    h = q["h"]
    i = q["pos"].pop(key)
    last = h.pop()
    if i < len(h):
        h[i] = last
        q["pos"][last[1]] = i
        j = ipq_sift_down(q, i)
        if j == i:
            ipq_sift_up(q, i)


def ipq_valid(q):
    """Heap order on the array + the index agreeing with it - both invariants, checked."""
    h, pos = q["h"], q["pos"]
    if len(pos) != len(h):
        return False
    for i, item in enumerate(h):
        if pos.get(item[1]) != i:
            return False
        if i and h[(i - 1) // 2] > item:
            return False
    return True


def ipq_sorted(q):
    """Drain a heap in Θ(n log n) - the reference answer for the checks."""
    h = {"h": list(q["h"]), "pos": dict(q["pos"])}
    return [ipq_pop(h) for _ in range(len(h["h"]))]


# ==========================================================================
#  Stage 5.4 - the experiment: a "trending now" leaderboard that changes all the time
# ==========================================================================
def stage5_ipq(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 54)

    # ---- the workload: view counters over listings, popularity ∝ 1/rank^0.8, only ever going up ----
    n_items = min(int(cap(100_000, ctx["n"], floor=1_000)), len(listings))
    n_events = int(cap(20_000, ctx["n"], floor=500))
    lid = listings["listing_id"].to_numpy()[:n_items].astype(np.int64)
    weight = 1.0 / np.arange(1, n_items + 1) ** 0.8
    weight /= weight.sum()
    views = rng.multinomial(n_events, weight)
    picked = rng.choice(n_items, size=n_events, p=weight)

    def fresh_heap():
        return ipq_build([(-int(v), int(k)) for v, k in zip(views, lid)])

    # ---- the stream of bumps, then both invariants checked against a plain sort ----
    q, t_build = timed(fresh_heap)
    ok_valid = ipq_valid(q)
    cnt = views.astype(np.int64).copy()
    t0 = time.perf_counter()
    for j in picked:
        cnt[j] += 1
        ipq_update(q, (-int(cnt[j]), int(lid[j])))
    t_update = (time.perf_counter() - t0) / n_events
    keyed = lambda: sorted((-int(c), int(k)) for c, k in zip(cnt, lid))
    _, t_sort = timed(keyed)
    print(f"{n_items:,} listings, {n_events:,} view events: Floyd build {fmt_s(t_build)}, both "
          f"invariants after the stream {ok_valid}, draining the heap == a full sort: "
          f"{ipq_sorted(q) == keyed()}")
    print(f"one bump costs {t_update * 1e6:.2f} µs with the index (Θ(log n)); re-sorting the "
          f"counters for every event instead would cost {fmt_s(t_sort)} each\n")

    # ---- the top of the board, read off the heap: 10 pops out of n entries ----
    qc = {"h": list(q["h"]), "pos": dict(q["pos"])}
    top10 = []
    for _ in range(10):
        neg, key = ipq_pop(qc)
        row = listings.loc[listings["listing_id"] == key].iloc[0]
        top10.append({"listing": key, "views": -neg, "address": row["address"],
                      "price": f"{row['price']:,.0f}"})
    tdf = pd.DataFrame(top10)
    table(tdf, caption="Stage 5: the leaderboard after the event stream, k pops of the indexed heap:")
    print(f"ten pops out of {n_items:,} entries - a heap never sorts what nobody asks about, and "
          f"the board is readable at every moment, not only after a nightly batch\n")
    record("5", "Indexed PQ (heap + index)", f"{n_items:,} items, {n_events:,} bumps",
           "Θ(log n) per priority change",
           f"{t_update * 1e6:.2f} µs per update, invariants {ok_valid}")

    # ---- what the index is worth: scan-then-sift, or a full rebuild, inside the same loop ----
    sizes = sorted({max(100, int(n_items * frac)) for frac in (0.02, 0.1, 0.5, 1.0)})
    rows = []
    for m in sizes:
        w = 1.0 / np.arange(1, m + 1) ** 0.8
        w /= w.sum()
        keys = lid[:m]
        vals = rng.multinomial(max(2 * m, 200), w)
        heap_of = lambda vals=vals, keys=keys: ipq_build(
            [(-int(v), int(k)) for v, k in zip(vals, keys)])
        qm, t_b = timed(heap_of)
        vv = vals.astype(np.int64).copy()
        bumps = rng.choice(m, size=200, p=w)
        t0 = time.perf_counter()
        for j in bumps:
            vv[j] += 1
            ipq_update(qm, (-int(vv[j]), int(keys[j])))
        t_i = (time.perf_counter() - t0) / len(bumps)
        cold = rng.integers(0, m, 20)       # a uniformly random key: the scan's average case
        t0 = time.perf_counter()
        for j in cold:
            vv[j] += 1
            ipq_scan_update(qm, (-int(vv[j]), int(keys[j])))
        t_s = (time.perf_counter() - t0) / len(cold)
        rows.append({"items": m, "build (ms)": t_b * 1e3,
                     "indexed update (µs)": t_i * 1e6, "scan + sift (µs)": t_s * 1e6,
                     "rebuild instead (µs)": t_b * 1e6})
    sdf = pd.DataFrame(rows).set_index("items")
    table(sdf.round(2), index=True,
          caption="Stage 5: one priority change - with the index, with a scan, or by rebuilding:")
    ratio = sdf["scan + sift (µs)"].iloc[-1] / sdf["indexed update (µs)"].iloc[-1]
    print(f"at {sizes[-1]:,} items the scan of a uniformly random key costs {ratio:.0f}× the indexed "
          f"update, and rebuilding costs "
          f"{sdf['rebuild instead (µs)'].iloc[-1] / sdf['indexed update (µs)'].iloc[-1]:.0f}× - the index "
          f"buys back the Θ(n) that a plain heap hides inside \"find the item\". The skewed stream is the "
          f"scan's best case (hot keys sit near the root), so the gap only grows with n\n")
    record("5", "Indexed PQ vs scan / rebuild", f"one update at {sizes[-1]:,} items",
           "Θ(log n) vs Θ(n)",
           f"{sdf['indexed update (µs)'].iloc[-1]:.2f} µs vs {sdf['scan + sift (µs)'].iloc[-1]:.2f} µs "
           f"({ratio:.0f}×)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].loglog(sdf.index, sdf["indexed update (µs)"], "o-", label="indexed PQ: Θ(log n)")
    ax[0].loglog(sdf.index, sdf["scan + sift (µs)"], "s-", label="scan for the item, then sift: Θ(n)")
    ax[0].loglog(sdf.index, sdf["rebuild instead (µs)"], "^--", label="rebuild the whole heap: Θ(n)")
    ax[0].set_xlabel("items in the heap"); ax[0].set_ylabel("time per priority change, µs")
    ax[0].set_title("the index removes the hidden Θ(n)"); ax[0].legend(fontsize=8)
    ypos = np.arange(len(tdf))[::-1]
    ax[1].barh(ypos, tdf["views"], color="tab:blue")
    ax[1].set_yticks(ypos)
    ax[1].set_yticklabels([a if len(a) <= 28 else a[:26] + "…" for a in tdf["address"]], fontsize=7)
    ax[1].set_xlabel("views after the stream")
    ax[1].set_title("top 10 of the leaderboard, popped from the indexed heap")
    save_plot(fig, "stage5_indexed_pq.png")
    return {"board": tdf, "scale": sdf, "t_update": t_update, "items": n_items,
            "events": n_events, "valid": ok_valid}



