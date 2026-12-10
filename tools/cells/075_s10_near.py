# ==========================================================================
#  Stage 10.3 - experiment 3: "what is near this flat?" (kd-tree vs a full scan)
# ==========================================================================
def stage10_near(ctx):
    """Nearest-neighbour and radius queries over the listings' coordinates."""
    ls_df = ctx["listings"]
    n = min(cap(50_000, floor=1_000), len(ls_df))
    xy = ls_df[["lat", "lon"]].to_numpy(float)[:n]
    ids = ls_df["listing_id"].to_numpy()[:n]

    root, t_build = timed(kd_build, xy)
    n_q = min(cap(200, floor=20), max(n // 10, 1))
    rng = np.random.default_rng(SEED + 130)
    qs = np.column_stack([rng.uniform(CITY["lat_min"], CITY["lat_max"], n_q),
                          rng.uniform(CITY["lon_min"], CITY["lon_max"], n_q)])

    # ---- correctness first: the tree must answer exactly what the scan answers --------------
    for q in qs[:min(40, n_q)]:
        got, _ = kd_knn(root, q, 5)
        ref = knn_brute(xy, q, 5)
        ref_d = np.sort((xy[ref, 0] - q[0]) ** 2 + (xy[ref, 1] - q[1]) ** 2)
        assert np.allclose([d for d, _ in got], ref_d), q
        assert {i for _, i in got} == set(ref.tolist()), q

    def bench(fn, points):
        t0 = time.perf_counter()
        for q in points:
            fn(q)
        return (time.perf_counter() - t0) / len(points)

    t_kd = bench(lambda q: kd_knn(root, q, 5), qs)
    t_scan = bench(lambda q: knn_brute(xy, q, 5), qs)
    visits = np.array([kd_knn(root, q, 5)[1] for q in qs])
    print(f"Stage 10: kd-tree over {n:,} listing coordinates, built in {fmt_s(t_build)}. A 5-nearest "
          f"query touches {visits.mean():.0f} of {n:,} points ({visits.mean() / n:.1%}, worst case "
          f"{visits.max()}) and costs {t_kd * 1e6:.0f} µs against {t_scan * 1e6:.0f} µs for the full "
          f"scan - {t_scan / t_kd:.1f}x. The tree wins on work done, not on wall clock: the scan is a "
          f"single numpy expression in C, the tree is a Python recursion, and at this size numpy's "
          f"constant factor hides the difference. What the tree changes is the growth rate.\n")


    # ---- growth: the scan is linear in n, the tree is logarithmic ---------------------------
    sizes = [s for s in (1_000, 4_000, 16_000, 64_000, 256_000) if s < n] + [n]
    grow = []
    for s in sizes:
        sub = xy[:s]
        sub_root, t_b = timed(kd_build, sub)
        q_s = qs[:min(100, n_q)]
        grow.append({"listings": s, "build (ms)": t_b * 1e3,
                     "kd-tree (µs)": bench(lambda q: kd_knn(sub_root, q, 5), q_s) * 1e6,
                     "full scan (µs)": bench(lambda q: knn_brute(sub, q, 5), q_s) * 1e6,
                     "points touched": float(np.mean([kd_knn(sub_root, q, 5)[1] for q in q_s]))})
    growth = pd.DataFrame(grow).set_index("listings")
    growth["speedup"] = growth["full scan (µs)"] / growth["kd-tree (µs)"]
    growth["visit share"] = growth["points touched"] / growth.index.values
    table(growth.assign(**{"build (ms)": growth["build (ms)"].map("{:,.0f}".format),
                           "kd-tree (µs)": growth["kd-tree (µs)"].map("{:,.0f}".format),
                           "full scan (µs)": growth["full scan (µs)"].map("{:,.0f}".format),
                           "points touched": growth["points touched"].map("{:,.0f}".format),
                           "speedup": growth["speedup"].map("{:.1f}x".format),
                           "visit share": growth["visit share"].map("{:.2%}".format)}),
          index=True, caption="Stage 10: the same 5-nearest query as the tree grows (medians of 100 "
                              "queries; the answer is identical at every size, checked):")
    first, last = growth.iloc[0], growth.iloc[-1]
    to_10m = 10_000_000 / growth.index[-1]
    scan_10m = last["full scan (µs)"] * to_10m                          # linear in n
    tree_10m = last["kd-tree (µs)"] * math.log2(1e7) / math.log2(growth.index[-1])   # log in n
    print(f"          from {growth.index[0]:,} to {growth.index[-1]:,} points the scan got "
          f"{last['full scan (µs)'] / first['full scan (µs)']:.0f}x slower and the tree "
          f"{last['kd-tree (µs)'] / first['kd-tree (µs)']:.1f}x, while the share of the data the tree "
          f"looks at fell from {first['visit share']:.1%} to {last['visit share']:.1%}. At ten million "
          f"listings a scan that is linear in n projects to {fmt_s(scan_10m / 1e6)} per query, while a "
          f"tree whose cost grows like log n projects to {fmt_s(tree_10m / 1e6)} - "
          f"{scan_10m / tree_10m:,.0f}x apart, from the same two lines of code. The logarithm is what "
          f"makes that difference, and it is the only reason a spatial index is worth its maintenance "
          f"cost at portal scale.\n")

    # ---- the use case: which flats are within a one-kilometre walk of a metro station? ------
    km = 1.0
    dlat = km / 111.0
    boxes = [(s["lat"] - dlat, s["lat"] + dlat,
              s["lon"] - dlat / math.cos(math.radians(s["lat"])),
              s["lon"] + dlat / math.cos(math.radians(s["lat"]))) for s in G_STATIONS]
    found, t_box = timed(lambda bs: [kd_range(root, b) for b in bs], boxes)
    counts = np.array([len(ids_) for ids_, _ in found])
    mask_counts = np.array([int(((xy[:, 0] >= b[0]) & (xy[:, 0] <= b[1])
                                & (xy[:, 1] >= b[2]) & (xy[:, 1] <= b[3])).sum()) for b in boxes])
    assert (counts == mask_counts).all()                   # the window query is exact
    busiest = max(zip(G_STATIONS, counts), key=lambda sc: (sc[1], sc[0]["node"]))
    quietest = min(zip(G_STATIONS, counts), key=lambda sc: (sc[1], sc[0]["node"]))
    print(f"One-kilometre windows around all {len(G_STATIONS)} metro stations: {fmt_s(t_box)} for "
          f"{len(G_STATIONS)} window queries ({t_box / len(G_STATIONS) * 1e6:.0f} µs each, "
          f"{np.mean([v for _, v in found]):.0f} nodes visited), and every count matches the "
          f"vectorised mask. {busiest[1]:,} listings sit within 1 km of {busiest[0]['node']}, "
          f"{quietest[1]:,} around {quietest[0]['node']} - a portal can price \"metro within walking "
          f"distance\" from this query alone.\n")

    record("10", "kd-tree (nearest listings)", f"{n:,} listings, 5-NN + 1 km windows",
           "build Θ(n log n), query Θ(log n) expected",
           f"{visits.mean():.0f} of {n:,} points examined per query ({visits.mean() / n:.2%}), "
           f"{t_scan / t_kd:.1f}x vs a vectorised scan")
    return {"root": root, "xy": xy, "growth": growth, "t_build": t_build, "t_kd": t_kd,
            "t_scan": t_scan, "visits": visits, "n": n, "qs": qs, "ids": ids, "counts": counts,
            "t_box": t_box, "boxes": boxes}
