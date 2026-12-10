# ==========================================================================
#  Stage 3.4 - consistent hashing: placing listing photos on 5 storage servers
# ==========================================================================
def ring_build(servers, vnodes, hash_fn=poly_hash):
    """Each server gets `vnodes` points on the circle; the ring is the sorted list of points."""
    points = sorted((hash_fn(f"{s}#v{v}"), s) for s in servers for v in range(vnodes))
    return {"pos": [p for p, _ in points], "srv": [s for _, s in points]}


def ring_owner(ring, key, hash_fn=poly_hash):
    """The server of the first ring point at or after h(key), wrapping around the circle."""
    i = bisect.bisect_left(ring["pos"], hash_fn(key))
    return ring["srv"][i % len(ring["pos"])]


def stage3_ring(ctx):
    ids = ctx["listings"]["listing_id"].tolist()
    n_list = cap(len(ids), ctx["n"], floor=400)
    keys = [f"photo/{i}/{j}" for i in ids[:n_list] for j in range(5)]
    servers = [f"cdn{i}" for i in range(1, 6)]

    # --- why virtual nodes: 1 point per server gives a very uneven circle, 150 evens it out ---
    imbalance = {}
    for vn in (1, 150):
        ring = ring_build(servers, vn)
        share = Counter(ring_owner(ring, k) for k in keys)
        shares = np.array([share[s] for s in servers], dtype=float) / len(keys)
        imbalance[vn] = shares
        print(f"v = {vn:3d} virtual nodes per server: share of {len(keys):,} photos "
              f"{np.round(shares, 3).tolist()} -> max/min = {shares.max() / shares.min():.2f} "
              f"(ideal {1 / len(servers):.3f} each)")
    record("3", "consistent hashing, 5 servers", f"{len(keys):,} photo keys",
           "each server gets ≈ 20 % of the keys",
           f"v = 150: max/min = {imbalance[150].max() / imbalance[150].min():.2f}, "
           f"v = 1: {imbalance[1].max() / imbalance[1].min():.2f}")

    # --- adding a 6th server: the ring moves ~1/6 of the keys, hash % 5 -> hash % 6 moves ~5/6 ---
    old = ring_build(servers, 150)
    new = ring_build(servers + ["cdn6"], 150)
    before = {k: ring_owner(old, k) for k in keys}
    moved_ring = sum(1 for k in keys if ring_owner(new, k) != before[k])
    moved_mod = sum(1 for k in keys if poly_hash(k) % 6 != poly_hash(k) % 5)
    print(f"\nadding server cdn6: consistent hashing re-places {moved_ring / len(keys):.1%} of the photos "
          f"(ideal 1/6 = 16.7 %), modulo hashing re-places {moved_mod / len(keys):.1%} (ideal 5/6 = 83.3 %)")
    _, t_lookup = median_time(lambda: [ring_owner(new, k) for k in keys[:2_000]])
    print(f"ring lookup: {fmt_s(t_lookup)} for 2 000 keys = {fmt_s(t_lookup / 2_000)} per key "
          f"(binary search over {len(new['pos']):,} ring points, O(log S·V))\n")
    record("3", "consistent hashing", f"1 server added to 5, {len(keys):,} photos",
           "moves ≈ 1/6 of the keys (modulo: ≈ 5/6)",
           f"ring {moved_ring / len(keys):.1%} vs modulo {moved_mod / len(keys):.1%}")

    ctx["hash"] = {"m": None, "keys": keys[:n_list], "moved_ring": moved_ring / len(keys),
                   "moved_mod": moved_mod / len(keys)}
    return ctx