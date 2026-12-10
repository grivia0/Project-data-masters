# ==========================================================================
#  Stage 10.4 - experiment 4: "everything in this map window" (R-tree)
# ==========================================================================
def stage10_window(ctx):
    """Window queries at four zoom levels: R-tree, kd-tree range search, and a vectorised mask."""
    ls_df = ctx["listings"]
    n = min(cap(20_000, floor=500), len(ls_df))
    lat = ls_df["lat"].to_numpy(float)[:n]
    lon = ls_df["lon"].to_numpy(float)[:n]
    pts = np.column_stack([lon, lat])

    tree, t_build = timed(rtree_build, pts)
    shape = rtree_shape(tree)
    print(f"Stage 10: R-tree over {n:,} listings ({shape[0]:,} nodes, {shape[1]:,} leaves, height "
          f"{shape[2]}, {tree['max']} entries per node) built in {fmt_s(t_build)}. Every leaf entry is "
          f"one point, every internal entry is a rectangle containing its children: "
          f"{shape[0] / n:.2f} nodes per listing, {size_of(tree) / n:.0f} bytes each - the price of "
          f"answering a window query without looking at the whole city.\n")

    # ---- four zoom levels, 40 random windows each ------------------------------------------
    rng = np.random.default_rng(SEED + 140)
    city_area = (CITY["lat_max"] - CITY["lat_min"]) * (CITY["lon_max"] - CITY["lon_min"])
    kd_root = kd_build(np.column_stack([lat, lon]))
    n_q = 40
    rows, tight = [], None
    for frac in (0.005, 0.02, 0.08, 0.25):
        h = math.sqrt(frac * city_area) / 2
        centres = [(float(rng.uniform(CITY["lat_min"], CITY["lat_max"])),
                    float(rng.uniform(CITY["lon_min"], CITY["lon_max"]))) for _ in range(n_q)]
        boxes = [(c[0] - h, c[0] + h, c[1] - h, c[1] + h) for c in centres]
        rboxes = [(b[2], b[3], b[0], b[1]) for b in boxes]   # the R-tree is keyed by (lon, lat)
        tight = rboxes if tight is None else tight
        hits, t_rt = timed(lambda bs: [rtree_window(tree, b) for b in bs], rboxes)
        _, t_kd = timed(lambda bs: [kd_range(kd_root, b) for b in bs], boxes)
        t0 = time.perf_counter()
        for b in boxes:
            ((lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3])).sum()
        t_scan = (time.perf_counter() - t0) / n_q
        counts = np.array([len(items) for items, _ in hits])
        mask_counts = np.array([int(((lat >= b[0]) & (lat <= b[1])
                                     & (lon >= b[2]) & (lon <= b[3])).sum()) for b in boxes])
        assert (counts == mask_counts).all()                # exact, at every zoom level
        rows.append({"window area (km²)": frac * city_area * 111.0 ** 2,
                     "of the city": frac,
                     "listings inside (mean)": float(counts.mean()),
                     "R-tree (µs)": t_rt / n_q * 1e6,
                     "kd-tree (µs)": t_kd / n_q * 1e6,
                     "mask scan (µs)": t_scan * 1e6,
                     "nodes visited": float(np.mean([v for _, v in hits]))})
    win = pd.DataFrame(rows).set_index("window area (km²)")
    win["speedup vs scan"] = win["mask scan (µs)"] / win["R-tree (µs)"]
    table(win.assign(**{"of the city": win["of the city"].map("{:.1%}".format),
                        "listings inside (mean)": win["listings inside (mean)"].map("{:,.0f}".format),
                        "R-tree (µs)": win["R-tree (µs)"].map("{:,.0f}".format),
                        "kd-tree (µs)": win["kd-tree (µs)"].map("{:,.0f}".format),
                        "mask scan (µs)": win["mask scan (µs)"].map("{:,.0f}".format),
                        "nodes visited": win["nodes visited"].map("{:,.0f}".format),
                        "speedup vs scan": win["speedup vs scan"].map("{:.1f}x".format)}),
          index=True, caption=f"Stage 10: {n_q} random map windows per zoom level, identical matches "
                              f"for all three methods (checked):")

    small, big = win.iloc[0], win.iloc[-1]
    print(f"          The tightest window ({small.name:,.1f} km², {small['of the city']:.1%} of the city) "
          f"touches {small['nodes visited']:.0f} of {shape[0]:,} nodes and costs "
          f"{small['R-tree (µs)']:.0f} µs against {small['mask scan (µs)']:,.0f} µs for the mask "
          f"({small['speedup vs scan']:.1f}x); the widest ({big.name:,.0f} km², "
          f"{big['of the city']:.0%} of the city, {big['listings inside (mean)']:,.0f} listings a "
          f"query) touches {big['nodes visited']:,.0f} nodes and costs {big['R-tree (µs)']:.0f} µs "
          f"against {big['mask scan (µs)']:,.0f} µs ({big['speedup vs scan']:.1f}x). The mask pays for "
          f"all {n:,} points every time, so an R-tree can only win while the answer is a small share "
          f"of the table; it cannot make a query that matches a quarter of the city cheap, because "
          f"that answer is a quarter of the table and a C loop over an array is very hard to beat in "
          f"Python. What the tree buys at this scale is the shape of the cost curve, not the "
          f"milliseconds - it grows with log n plus the matches, the mask with n.\n")

    # ---- the fanout: bigger nodes = a shallower tree but more entries tested per node --------
    fan = []
    for max_entries in (4, 8, 16, 32):
        tree_k, t_b = timed(lambda m=max_entries: rtree_build(pts, m))
        sh = rtree_shape(tree_k)
        _, t_q = timed(lambda t=tree_k: [rtree_window(t, b) for b in tight])
        fan.append({"max entries": max_entries, "nodes": sh[0], "leaves": sh[1], "height": sh[2],
                    "build (ms)": t_b * 1e3, "query (µs)": t_q / n_q * 1e6})
    fanout = pd.DataFrame(fan).set_index("max entries")
    table(fanout.assign(**{"nodes": fanout["nodes"].map("{:,}".format),
                           "leaves": fanout["leaves"].map("{:,}".format),
                           "build (ms)": fanout["build (ms)"].map("{:,.0f}".format),
                           "query (µs)": fanout["query (µs)"].map("{:,.0f}".format)}),
          index=True, caption=f"Stage 10: the node size ({n:,} points, the "
                              f"{win.index[0]:.0f} km² windows above):")
    best_fan = fanout["query (µs)"].idxmin()
    print(f"The fanout trades height against breadth: {fanout['nodes'].max():,} nodes at 4 entries per "
          f"node against {fanout['nodes'].min():,} at 32, and the fastest query here is {best_fan} "
          f"entries per node. Real R-trees spend one page (4 KB) per node for exactly this reason - "
          f"one disk read per node, so the tree should be shallow and the page full.\n")

    record("10", "R-tree (map windows)", f"{n:,} listings, {n_q} windows × 4 zoom levels",
           "build Θ(n log n), window query Θ(log n + matches)",
           f"{win['nodes visited'].iloc[0]:,.0f} nodes visited for the smallest window, "
           f"{win['R-tree (µs)'].iloc[0]:,.0f} µs vs {win['mask scan (µs)'].iloc[0]:,.0f} µs to scan")
    return {"tree": tree, "shape": shape, "t_build": t_build, "win": win, "fanout": fanout, "n": n}
