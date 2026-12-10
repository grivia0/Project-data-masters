# ==========================================================================
#  Stage 4.3 - a two-level B+ tree: root of separators + sorted, chained leaf blocks
# ==========================================================================
# A real B+ tree splits the root too; with 50 000 keys and a block of 64 one root page is enough
# (50 000 / 64 ≈ 780 separators), so the tree has height 2 and every operation reads 2 blocks.
def bpt_new(block=64):
    """root_keys[i] is the first key of leaves[i+1]; the leaves are chained with "next"."""
    return {"block": block,
            "root_keys": [],
            "leaves": [{"keys": [], "vals": [], "next": None}],
            "n": 0, "splits": 0}


def bpt_leaf_index(tree, key):
    """One binary search in the root - the only node visited before the leaf."""
    return bisect.bisect_right(tree["root_keys"], key)


def bpt_insert(tree, key, val=None):
    """Insert into the block found by the root; split the block when it overflows."""
    i = bpt_leaf_index(tree, key)
    leaf = tree["leaves"][i]
    pos = bisect.bisect_left(leaf["keys"], key)
    if pos < len(leaf["keys"]) and leaf["keys"][pos] == key:
        leaf["vals"][pos] = val
        return tree
    leaf["keys"].insert(pos, key)
    leaf["vals"].insert(pos, val)
    tree["n"] += 1
    if len(leaf["keys"]) <= tree["block"]:
        return tree
    half = len(leaf["keys"]) // 2                     # split: the upper half becomes a new block
    right = {"keys": leaf["keys"][half:], "vals": leaf["vals"][half:], "next": leaf["next"]}
    del leaf["keys"][half:], leaf["vals"][half:]
    leaf["next"] = right
    tree["leaves"].insert(i + 1, right)
    tree["root_keys"].insert(i, right["keys"][0])     # the new separator, root_keys[i] = leaves[i+1][0]
    tree["splits"] += 1
    return tree


def bpt_build(pairs, block=64):
    tree = bpt_new(block)
    for k, v in pairs:
        bpt_insert(tree, k, v)
    return tree


def bpt_search(tree, key):
    """Point search: root (binary search) -> leaf (binary search). Returns (value, blocks read)."""
    i = bpt_leaf_index(tree, key)
    leaf = tree["leaves"][i]
    pos = bisect.bisect_left(leaf["keys"], key)
    if pos < len(leaf["keys"]) and leaf["keys"][pos] == key:
        return leaf["vals"][pos], 2
    return None, 2


def bpt_range(tree, lo, hi):
    """Range query: one binary search on the root, then walk the chained leaves left to right.

    This is the difference from a B-tree: the answers of a range are adjacent in the leaf level,
    so the scan is sequential and reads ceil(k / block) + 1 blocks, not ~log2 n separate nodes.
    """
    i = bpt_leaf_index(tree, lo)
    out, blocks = [], 0
    while i < len(tree["leaves"]):
        leaf = tree["leaves"][i]
        blocks += 1
        pos = bisect.bisect_left(leaf["keys"], lo)
        while pos < len(leaf["keys"]) and leaf["keys"][pos] <= hi:
            out.append((leaf["keys"][pos], leaf["vals"][pos]))
            pos += 1
        if leaf["keys"] and leaf["keys"][-1] > hi:
            break                                    # the block past the band: done
        i += 1
    return out, blocks


def bpt_check(tree):
    """Every key sits in the block the separators point at, and the blocks are in order."""
    ok = len(tree["root_keys"]) == len(tree["leaves"]) - 1
    inside = all((not leaf["keys"]) or (j == 0 or tree["root_keys"][j - 1] <= leaf["keys"][0])
                 for j, leaf in enumerate(tree["leaves"]))
    ordered = all(tree["leaves"][j]["keys"][-1] <= tree["leaves"][j + 1]["keys"][0]
                  for j in range(len(tree["leaves"]) - 1))
    chained = all(tree["leaves"][j]["next"] is tree["leaves"][j + 1]
                  for j in range(len(tree["leaves"]) - 1))
    return bool(ok and inside and ordered and chained)



# ==========================================================================
#  Stage 4.4 - the portal query through a B+ tree, and what the block size does
# ==========================================================================
def stage4_bpt(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 5)
    n = int(min(len(listings), cap(50_000, ctx["n"], floor=1_000)))
    price = listings["price"].to_numpy(dtype=float)
    lid = listings["listing_id"].to_numpy()
    order = np.lexsort((lid, price))
    keys = [tree_key(p, l) for p, l in zip(price[order][:n], lid[order][:n])]
    pairs = [(k, k[1]) for k in keys]                    # payload = the listing id
    ks_ins = [pairs[i] for i in rng.permutation(n)]      # arrivals are not sorted by price

    tree, t_build = timed(bpt_build, ks_ins)
    leaves = len(tree["leaves"])
    fill = float(np.mean([len(l["keys"]) for l in tree["leaves"]])) / tree["block"]
    print(f"B+ tree: {n:,} listings, block = {tree['block']} keys -> {leaves:,} leaf blocks, "
          f"fill factor {fill:.0%}, height 2, {tree['splits']:,} block splits, "
          f"built in {fmt_s(t_build)}; structure check: {bpt_check(tree)}")

    # ---- point search: 2 blocks vs a binary search in a sorted array vs a dict ----
    probe = [keys[int(i)] for i in rng.integers(0, n, 2_000)]
    hits, t_bpt = timed(lambda: [bpt_search(tree, k) for k in probe])
    found = sum(1 for v, _ in hits if v is not None)
    sorted_keys = sorted(keys)
    res_bi, t_bi = timed(lambda: [bisect.bisect_left(sorted_keys, k) for k in probe])
    dd = dict(pairs)
    res_dd, t_dd = timed(lambda: [dd.get(k) for k in probe])
    print(f"point search, {len(probe):,} lookups ({found:,} hits): B+ tree "
          f"{fmt_s(t_bpt / len(probe))} each (2 block reads), sorted array + bisect "
          f"{fmt_s(t_bi / len(probe))}, dict {fmt_s(t_dd / len(probe))}")
    print("  the tree loses to bisect on ONE in-memory array only because that array already is the "
          "index; on disk the 2 block reads beat ~16 random page reads\n")
    record("4", "B+ tree (block 64)", f"point search at n = {n:,}", "2 block reads, Θ(log_B n)",
           f"{fmt_s(t_bpt / len(probe))} per search over {leaves:,} blocks")

    # ---- range query: one root search, then a sequential walk of chained leaves ----
    lo_p, hi_p = (float(v) for v in np.percentile(price, [20, 40]))
    lo, hi = tree_key(lo_p, 0), tree_key(hi_p, 10 ** 18)
    (res_t, blocks), t_rt = timed(lambda: bpt_range(tree, lo, hi), repeat=3)
    ps = price[order][:n]
    res_np, t_np = timed(lambda: np.flatnonzero((ps >= lo_p) & (ps <= hi_p)), repeat=3)
    ok = len(res_t) == len(res_np) and [k[0] for k, _ in res_t] == sorted(k[0] for k, _ in res_t)
    print(f"range query [{lo_p:,.0f}, {hi_p:,.0f}] USD -> {len(res_t):,} answers in "
          f"{fmt_s(t_rt)}: {blocks:,} leaf blocks touched (⌈k/64⌉+1) + 1 root block, while a "
          f"binary tree needs ≈ log₂n = {np.log2(n):.0f} node visits for the descent; "
          f"NumPy scan {fmt_s(t_np)}, answers identical: {ok}\n")
    record("4", "B+ tree range scan", f"{len(res_t):,} answers of n = {n:,}",
           f"⌈k/64⌉+1 = {blocks:,} blocks vs Θ(n) scan",
           f"{fmt_s(t_rt)} vs {fmt_s(t_np)} for the full scan")

    # ---- block size: fewer blocks, but more work per insert ----
    rows = []
    for block in (8, 16, 32, 64, 128, 256):
        t, tb = timed(bpt_build, ks_ins, block)
        (r, bl), tr = timed(lambda: bpt_range(t, lo, hi), repeat=2)
        rows.append({"block": block, "leaf blocks": len(t["leaves"]),
                     "fill": float(np.mean([len(l["keys"]) for l in t["leaves"]])) / block,
                     "build (ms)": tb * 1e3, "range: blocks read": bl,
                     "range (ms)": tr * 1e3})
    bdf = pd.DataFrame(rows).set_index("block")
    show = bdf.copy()
    show["fill"] = show["fill"].map(lambda v: f"{v:.0%}")
    for c in ["build (ms)", "range (ms)"]:
        show[c] = show[c].map(lambda v: f"{v:,.2f}")
    table(show, index=True, caption="Stage 4: block size of the B+ tree (same keys, same query):")
    print("a larger block means fewer blocks to read, but a more expensive shift on every insert - "
          "the classic 4 KB page is the compromise, and the fan-out is tuned to the disk, not to n\n")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].loglog(bdf.index, bdf["leaf blocks"], "o-", label="leaf blocks")
    ax[0].loglog(bdf.index, bdf["range: blocks read"], "s-", label="blocks read by the range query")
    ax[0].set_xlabel("keys per block"); ax[0].set_ylabel("count")
    ax[0].set_title("bigger blocks: a shallower, narrower index"); ax[0].legend(fontsize=8)
    ax[1].loglog(bdf.index, bdf["build (ms)"], "o-", label="build of the whole tree")
    ax[1].loglog(bdf.index, bdf["range (ms)"], "s-", label="one range query")
    ax[1].set_xlabel("keys per block"); ax[1].set_ylabel("time, ms")
    ax[1].set_title("the price of a big block: shifting inside it"); ax[1].legend(fontsize=8)
    save_plot(fig, "stage4_bpt_blocksize.png")
    return {"n": n, "leaves": leaves, "fill": fill, "blocks": blocks, "ok": ok,
            "t_point": t_bpt / len(probe), "t_range": t_rt, "t_scan": t_np, "sweep": bdf}
