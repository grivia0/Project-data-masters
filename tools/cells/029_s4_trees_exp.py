# ==========================================================================
#  Stage 4.2 - BST vs AVL: heights for sorted and random insertion, range queries
# ==========================================================================
def stage4_trees(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 4)
    n_all = len(listings)
    n_max = int(min(n_all, cap(32_000, ctx["n"], floor=1_000)))

    # keys sorted by price: exactly what a price-ordered export hands to an index
    price = listings["price"].to_numpy(dtype=float)
    lid = listings["listing_id"].to_numpy()
    order = np.lexsort((lid, price))
    keys_all = [tree_key(p, l) for p, l in zip(price[order], lid[order])]

    sizes = sorted({min(n_max, m) for m in (1_000, 2_000, 4_000, 8_000, 16_000, 32_000)})
    rows, steps_rows = [], []
    for n in sizes:
        ks = keys_all[:n]
        ks_rnd = [ks[i] for i in rng.permutation(n)]
        probe = [ks[int(i)] for i in rng.integers(0, n, 200)]

        (root_rnd, tot_rnd, worst_rnd), t_rnd = timed(bst_build, ks_rnd)
        # one permutation is one sample: average the height over 5 shuffles so the row is monotone
        hs = [tree_height(root_rnd)] + [tree_height(bst_build([ks[i] for i in rng.permutation(n)])[0])
                                        for _ in range(4)]
        h_rnd = float(np.mean(hs))
        steps_rnd = float(np.mean([tree_search(root_rnd, k)[1] for k in probe]))

        stats = {}
        root_avl, t_avl = timed(avl_build, ks, stats)
        h_avl, ok_avl, n_avl = avl_check(root_avl)
        steps_avl = float(np.mean([tree_search(root_avl, k)[1] for k in probe]))

        rows.append({"n": n, "BST random h": h_rnd, "BST random steps": steps_rnd,
                     "AVL h (sorted input)": h_avl - 1, "AVL steps": steps_avl,
                     "log2 n": np.log2(n), "1.44*log2(n+2)": 1.4405 * np.log2(n + 2),
                     "red-black bound 2*log2(n+1)": 2 * np.log2(n + 1),
                     "BST build (ms)": t_rnd * 1e3, "AVL build (ms)": t_avl * 1e3})
        steps_rows.append({"n": n, "BST random": steps_rnd, "AVL": steps_avl,
                           "worst-case BST path": worst_rnd, "nodes": n_avl})
    hdf = pd.DataFrame(rows).set_index("n")

    disp = hdf[["BST random h", "AVL h (sorted input)", "log2 n", "1.44*log2(n+2)",
                "red-black bound 2*log2(n+1)", "BST random steps", "AVL steps"]].copy()
    disp["BST random h"] = disp["BST random h"].map(lambda v: f"{v:.1f}")
    disp["AVL h (sorted input)"] = disp["AVL h (sorted input)"].map(lambda v: f"{v:.0f}")
    for c in ["log2 n", "1.44*log2(n+2)", "red-black bound 2*log2(n+1)", "BST random steps",
              "AVL steps"]:
        disp[c] = disp[c].map(lambda v: f"{v:.2f}")
    table(disp, index=True, caption="Stage 4: height of a BST and of an AVL tree, random vs sorted keys:")
    print(f"random BST: mean h = {hdf['BST random h'].iloc[-1]:.1f} at n = {sizes[-1]:,} (5 shuffles), "
          f"i.e. {hdf['BST random h'].iloc[-1] / np.log2(sizes[-1]):.2f}·log2 n - between the perfectly "
          f"balanced log2 n and the asymptotic random-BST constant 4.311·ln n ≈ 2.99·log2 n (that "
          f"constant converges slowly, so small trees sit well below it)")
    print(f"AVL, built from the SAME keys in sorted order: h = {hdf['AVL h (sorted input)'].iloc[-1]:.0f}, "
          f"inside the AVL bound 1.44·log2(n+2) = {1.4405 * np.log2(sizes[-1] + 2):.1f} and far inside "
          f"the red-black bound 2·log2(n+1) = {2 * np.log2(sizes[-1] + 1):.1f}")
    stats_rnd = {}
    _, t_avl_rnd = timed(avl_build, ks_rnd, stats_rnd)
    print(f"rotations on the sorted input: {stats} - a monotonically growing chain only ever leans "
          f"right; on a random permutation the same code uses every case: {stats_rnd} "
          f"(build {fmt_s(t_avl_rnd)})\n")

    # ---- the degenerate case: a sorted export turns a BST into a linked list ----
    deg = [m for m in (500, 1_000, 2_000, 4_000) if m <= n_max]
    deg_rows = []
    for m in deg:
        ks = keys_all[:m]
        (root, tot, worst), t = timed(bst_build, ks)
        h = tree_height(root)
        probe = [ks[int(i)] for i in rng.integers(0, m, 50)]
        deg_rows.append({"m": m, "height": h, "build (ms)": t * 1e3,
                         "steps per search": float(np.mean([tree_search(root, k)[1] for k in probe])),
                         "m/2": m / 2})
    ddf = pd.DataFrame(deg_rows).set_index("m")
    table(ddf.round(2), index=True, caption="Stage 4: the same BST built from price-sorted keys:")
    if len(ddf) > 1:
        growth = ddf["build (ms)"].iloc[-1] / ddf["build (ms)"].iloc[0]
        print(f"height = m − 1 (a chain); doubling m multiplies the build time by {growth:.1f} "
              f"(Θ(m²): m from {deg[0]:,} to {deg[-1]:,} is a factor {deg[-1] / deg[0]:.0f} in m, "
              f"so {deg[-1] / deg[0]:.0f}² = {(deg[-1] / deg[0]) ** 2:.0f} expected)\n")
        record("4", "BST (sorted inserts)", f"chain of m = {deg[-1]:,} nodes", "Θ(m) height, Θ(m²) build",
               f"h = {ddf['height'].iloc[-1]:,} = m−1, build "
               f"{growth:.0f}× slower when m doubles")
    record("4", "BST (random inserts)", f"mean h at n = {sizes[-1]:,}", "Θ(log n)",
           f"h = {hdf['BST random h'].iloc[-1]:.1f} ≈ "
           f"{hdf['BST random h'].iloc[-1] / np.log2(sizes[-1]):.2f}·log2 n")
    record("4", "AVL tree", f"h at n = {sizes[-1]:,} (sorted input)", "≤ 1.4405·log₂(n+2)",
           f"h = {hdf['AVL h (sorted input)'].iloc[-1]:.0f}, "
           f"{hdf['AVL h (sorted input)'].iloc[-1] / np.log2(sizes[-1]):.2f}·log2 n, invariant ok = {ok_avl}")
    # ---- range query: "show the flats priced between the 20th and the 40th percentile" ----
    n_rng = int(min(n_all, cap(40_000, ctx["n"], floor=1_000)))
    ks = keys_all[:n_rng]
    lo_p, hi_p = (float(v) for v in np.percentile(price, [20, 40]))
    lo, hi = tree_key(lo_p, 0), tree_key(hi_p, 10 ** 18)
    ks_shuf = [ks[i] for i in rng.permutation(n_rng)]

    (root_b, _, _), t_build_b = timed(bst_build, ks_shuf)
    root_a, t_build_a = timed(avl_build, ks)
    res_b, t_b = timed(tree_range, root_b, lo, hi, repeat=3)
    res_a, t_a = timed(tree_range, root_a, lo, hi, repeat=3)
    price_sorted = price[order][:n_rng]
    res_s, t_s = timed(lambda: np.flatnonzero((price_sorted >= lo_p) & (price_sorted <= hi_p)),
                       repeat=3)

    prices_a = [k[0] for k, _ in res_a]
    prices_b = [k[0] for k, _ in res_b]
    ok = (len(res_a) == len(res_b) == len(res_s) and prices_a == prices_b
          and prices_a == sorted(prices_a))
    print(f"range query on n = {n_rng:,} listings, price in [{lo_p:,.0f}, {hi_p:,.0f}] USD -> "
          f"{len(res_a):,} answers")
    print(f"  AVL (sorted input)  query {fmt_s(t_a):>9}  Θ(log n + k)  build {fmt_s(t_build_a):>9}")
    print(f"  BST (random input)  query {fmt_s(t_b):>9}  same answers      build {fmt_s(t_build_b):>9}")
    print(f"  NumPy scan          query {fmt_s(t_s):>9}  Θ(n) over {n_rng:,} rows")
    print(f"  identical, sorted answers from both trees: {ok}; the tree never touches the rows "
          f"outside the band\n")
    record("4", "range query (AVL)", f"{len(res_a):,} answers out of n = {n_rng:,}",
           "Θ(log n + k) tree vs Θ(n) scan",
           f"{fmt_s(t_a)} vs {fmt_s(t_s)} for the scan = {t_s / t_a:.1f}×")

    # ---- scaling: a fixed result page (200 rows) at the 20th percentile, n grows by 16× ----
    # the tree pays Θ(log n) + 200 visited nodes, the scan pays Θ(n) whatever the page is
    scale_rows = []
    for m in sizes:
        ks_m = keys_all[:m]
        root_m, _ = timed(avl_build, [ks_m[i] for i in rng.permutation(m)])
        pos = m // 5
        lo_m, hi_m = ks_m[pos], ks_m[min(m - 1, pos + 200)]
        got, t_tree = timed(tree_range, root_m, lo_m, hi_m, repeat=3)
        arr = np.array([k[0] for k in ks_m], dtype=float)
        _, t_scan = timed(lambda: np.flatnonzero((arr >= lo_m[0]) & (arr <= hi_m[0])), repeat=3)
        scale_rows.append({"n": m, "page": len(got), "AVL tree (µs)": t_tree * 1e6,
                           "NumPy scan (µs)": t_scan * 1e6, "scan / tree": t_scan / t_tree})
    sdf = pd.DataFrame(scale_rows).set_index("n")
    table(sdf.round(2), index=True,
          caption="Stage 4: one page of 200 results from the 20th percentile, index size n:")
    cross = sdf[sdf["scan / tree"] > 1].index
    tree_cost = sdf["AVL tree (µs)"].iloc[-1] / sdf["AVL tree (µs)"].iloc[0]
    scan_cost = sdf["NumPy scan (µs)"].iloc[-1] / sdf["NumPy scan (µs)"].iloc[0]
    print(f"the index page costs {sdf['AVL tree (µs)'].iloc[0]:.1f} µs at n = {sizes[0]:,} and "
          f"{sdf['AVL tree (µs)'].iloc[-1]:.1f} µs at n = {sizes[-1]:,} ({tree_cost:.1f}× - Θ(log n) plus "
          f"the fixed 200-row page), the scan {scan_cost:.1f}× for {sizes[-1] // sizes[0]:.0f}× more rows")
    if len(cross):
        print(f"the tree overtakes the scan from n = {cross.min():,} and the gap keeps growing like "
              f"n / log n\n")
    else:
        print(f"inside this range (n ≤ {sizes[-1]:,}) the NumPy C loop still wins: building a "
              f"{sdf['page'].iloc[-1]:.0f}-row page in Python costs about the same as scanning all "
              f"{sizes[-1]:,} rows; the crossing moves up as n grows\n")
    record("4", "range query scaling", f"200-row page, n up to {sizes[-1]:,}", "Θ(log n + k) vs Θ(n)",
           f"tree {sdf['AVL tree (µs)'].iloc[-1]:.1f} µs vs scan {sdf['NumPy scan (µs)'].iloc[-1]:.1f} µs "
           f"at n = {sizes[-1]:,}")

    # ---- plots: height vs n, and build time vs n (random, AVL, sorted) ----
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.2))
    ns = hdf.index.to_numpy(dtype=float)
    ax[0].loglog(ns, hdf["BST random h"].to_numpy() + 1, "o-", label="BST, random insertion")
    ax[0].loglog(ns, hdf["AVL h (sorted input)"].to_numpy() + 1, "s-", label="AVL, sorted insertion")
    if len(ddf):
        ax[0].loglog(ddf.index.to_numpy(dtype=float), ddf["height"].to_numpy() + 1, "x--",
                     label="BST, sorted insertion (chain)")
    ax[0].loglog(ns, 1.4405 * np.log2(ns + 2), "k:", lw=1, label="1.44·log₂(n+2)  (AVL bound)")
    ax[0].loglog(ns, 2 * np.log2(ns + 1), "k--", lw=1, label="2·log₂(n+1)  (red-black bound)")
    ax[0].set_xlabel("keys inserted"); ax[0].set_ylabel("height (edges, +1 for the log scale)")
    ax[0].set_title("height: balanced vs degenerate"); ax[0].legend(fontsize=7)
    ax[1].loglog(ns, hdf["BST build (ms)"].to_numpy(), "o-", label="BST, random")
    ax[1].loglog(ns, hdf["AVL build (ms)"].to_numpy(), "s-", label="AVL, sorted input")
    if len(ddf):
        ax[1].loglog(ddf.index.to_numpy(dtype=float), ddf["build (ms)"].to_numpy(), "x--",
                     label="BST, sorted input")
    ax[1].set_xlabel("keys inserted"); ax[1].set_ylabel("build time, ms")
    ax[1].set_title("build: Θ(n log n) vs Θ(n²)"); ax[1].legend(fontsize=8)
    ax[2].loglog(sdf.index.to_numpy(dtype=float), sdf["AVL tree (µs)"].to_numpy(), "o-",
                 label="AVL range query, 200-row page")
    ax[2].loglog(sdf.index.to_numpy(dtype=float), sdf["NumPy scan (µs)"].to_numpy(), "s-",
                 label="NumPy scan of the same band")
    ax[2].set_xlabel("index size n"); ax[2].set_ylabel("time per query, µs")
    ax[2].set_title("range query: log n + k vs n"); ax[2].legend(fontsize=8)
    save_plot(fig, "stage4_trees_heights.png")
    return {"heights": hdf, "degenerate": ddf, "sizes": sizes, "keys": keys_all, "scaling": sdf,
            "range": {"n": n_rng, "answers": len(res_a), "ok": ok, "t_avl": t_a, "t_bst": t_b,
                      "t_scan": t_s}}

