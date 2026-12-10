# ==========================================================================
#  Stage 4.5 - segment tree over listing days: "new listings and average price in any range"
# ==========================================================================
def seg_build(tree, cnt, total, k, lo, hi):
    """Node k covers the days [lo, hi); children 2k and 2k+1; a leaf holds one day."""
    if hi - lo == 1:
        tree["cnt"][k] = int(cnt[lo])
        tree["sum"][k] = float(total[lo])
        return
    mid = (lo + hi) // 2
    seg_build(tree, cnt, total, 2 * k, lo, mid)
    seg_build(tree, cnt, total, 2 * k + 1, mid, hi)
    tree["cnt"][k] = tree["cnt"][2 * k] + tree["cnt"][2 * k + 1]
    tree["sum"][k] = tree["sum"][2 * k] + tree["sum"][2 * k + 1]


def seg_new(cnt, total):
    """Two arrays of size 4n; the root is node 1 and covers [0, n)."""
    n = len(cnt)
    tree = {"n": n, "cnt": [0] * (4 * n + 2), "sum": [0.0] * (4 * n + 2)}
    seg_build(tree, cnt, total, 1, 0, n)
    return tree


def seg_query(tree, qlo, qhi, k=1, lo=0, hi=None):
    """(count, price sum) for the day range [qlo, qhi) - Θ(log n) canonical segments."""
    hi = tree["n"] if hi is None else hi
    if qhi <= lo or hi <= qlo:                    # disjoint: the query contributes nothing
        return 0, 0.0
    if qlo <= lo and hi <= qhi:                   # the node lies inside the query: take it whole
        return tree["cnt"][k], tree["sum"][k]
    mid = (lo + hi) // 2
    c1, s1 = seg_query(tree, qlo, qhi, 2 * k, lo, mid)
    c2, s2 = seg_query(tree, qlo, qhi, 2 * k + 1, mid, hi)
    return c1 + c2, s1 + s2


def seg_update(tree, day, dcnt=1, dsum=0.0, k=1, lo=0, hi=None):
    """Θ(log n) point update: a listing is published on that day, so fix the log n nodes above it."""
    hi = tree["n"] if hi is None else hi
    tree["cnt"][k] += dcnt
    tree["sum"][k] += dsum
    if hi - lo == 1:
        return tree
    mid = (lo + hi) // 2
    if day < mid:
        return seg_update(tree, day, dcnt, dsum, 2 * k, lo, mid)
    return seg_update(tree, day, dcnt, dsum, 2 * k + 1, mid, hi)



# ==========================================================================
#  Stage 4.6 - the dashboard query: new listings and average price for any day range
# ==========================================================================
def stage4_seg(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 6)
    ts = pd.to_datetime(listings["listed_at"])
    day = (ts - ts.min()).dt.days.to_numpy()
    n_days = int(day.max()) + 1
    price = listings["price"].to_numpy(dtype=float)
    cnt = np.bincount(day, minlength=n_days).astype(np.int64)
    psum = np.bincount(day, weights=price, minlength=n_days)

    tree, t_build = timed(seg_new, cnt, psum)
    mem_tree, mem_raw = size_of(tree), size_of(cnt) + size_of(psum)
    print(f"segment tree over {n_days:,} days ({ts.min():%Y-%m-%d} … {ts.max():%Y-%m-%d}): "
          f"{len(listings):,} listings, built in {fmt_s(t_build)}, "
          f"{human(mem_tree)} instead of {human(mem_raw)} for the per-day arrays "
          f"(Θ(4n) nodes)")

    # ---- correctness: every answer compared with a NumPy slice ----
    bad = 0
    for _ in range(300):
        a, b = sorted(int(v) for v in rng.integers(0, n_days + 1, 2))
        c, s = seg_query(tree, a, b)
        bad += (c != int(cnt[a:b].sum())) or (abs(s - float(psum[a:b].sum())) > 1e-6)
    print(f"verification: 300 random day ranges, {bad} disagreements with NumPy bincount slices")

    # ---- the actual question: listings added and their average price ----
    a, b = int(n_days * 0.30), int(n_days * 0.55)
    c, s = seg_query(tree, a, b)
    d1, d2 = ts.min() + pd.Timedelta(days=a), ts.min() + pd.Timedelta(days=b)
    print(f"dashboard: {d1:%d %b %Y} … {d2:%d %b %Y} -> {c:,} new listings, average price "
          f"{s / max(c, 1):,.0f} USD  (one Θ(log n) query)")

    # ---- query cost vs range length: the tree is flat, the scan grows ----
    rows = []
    for length in (1, 7, 30, 90, 365, n_days):
        length = min(length, n_days)
        starts = [int(v) for v in rng.integers(0, n_days - length + 1, 200)]
        _, t_tree = timed(lambda: [seg_query(tree, st, st + length) for st in starts], repeat=3)
        _, t_scan = timed(lambda: [float(psum[st:st + length].sum()) for st in starts], repeat=3)
        rows.append({"days in range": length, "segment tree (µs)": t_tree / len(starts) * 1e6,
                     "NumPy slice sum (µs)": t_scan / len(starts) * 1e6})
    sdf = pd.DataFrame(rows).set_index("days in range")
    table(sdf.round(3), index=True,
          caption="Stage 4: one day-range query, 200 random ranges per row:")
    print(f"the tree pays for ~2·log2(n) = {2 * np.log2(n_days):.0f} node visits whatever the range is "
          f"(a full range is answered by the root alone, {sdf['segment tree (µs)'].iloc[-1]:.2f} µs), "
          f"while the NumPy scan pays per day; on an array of only {n_days:,} days the C loop is so "
          f"cheap that the tree wins only when the range covers most of the array\n")
    record("4", "segment tree (day ranges)", f"{n_days:,} days, {len(listings):,} listings",
           "Θ(log n) query / Θ(log n) update",
           f"{sdf['segment tree (µs)'].iloc[0]:.2f} µs for 1 day, {sdf['segment tree (µs)'].iloc[-1]:.2f} µs "
           f"for all {n_days:,} days: Θ(log n) nodes, independent of the range length")

    # ---- scaling: the same query on synthetic day axes 1e3 … 1e6 days, half the axis each time ----
    # the portal keeps years of history at hour granularity; here the difference becomes visible
    scale_rows = []
    for m in (1_000, 10_000, 100_000, 500_000):
        syn_cnt = rng.integers(1, 40, m).astype(np.int64)
        syn_sum = syn_cnt * rng.uniform(40_000, 300_000, m)
        syn, t_syn = timed(seg_new, syn_cnt, syn_sum)
        starts = [int(v) for v in rng.integers(0, m // 2, 100)]
        _, t_tr = timed(lambda: [seg_query(syn, st, st + m // 2) for st in starts], repeat=2)
        _, t_sc = timed(lambda: [float(syn_sum[st:st + m // 2].sum()) for st in starts], repeat=2)
        scale_rows.append({"days": m, "build (ms)": t_syn * 1e3,
                           "segment tree (µs)": t_tr / len(starts) * 1e6,
                           "NumPy slice sum (µs)": t_sc / len(starts) * 1e6})
    scdf = pd.DataFrame(scale_rows).set_index("days")
    table(scdf.round(2), index=True,
          caption="Stage 4: the same half-axis range query on synthetic day axes:")
    print(f"from {scdf.index[0]:,} to {scdf.index[-1]:,} days the tree costs "
          f"{scdf['segment tree (µs)'].iloc[-1] / scdf['segment tree (µs)'].iloc[0]:.1f}× more "
          f"(+ {np.log2(scdf.index[-1] / scdf.index[0]):.0f} levels), the scan "
          f"{scdf['NumPy slice sum (µs)'].iloc[-1] / scdf['NumPy slice sum (µs)'].iloc[0]:,.0f}× "
          f"(× {scdf.index[-1] / scdf.index[0]:,.0f} days): Θ(log n) against Θ(n), the crossing point "
          f"is around {scdf[scdf['segment tree (µs)'] < scdf['NumPy slice sum (µs)']].index.min() if (scdf['segment tree (µs)'] < scdf['NumPy slice sum (µs)']).any() else 'beyond 5e5'} days\n")
    record("4", "segment tree scaling", "half-axis query, 1e3…5e5 days", "Θ(log n) vs Θ(n)",
           f"tree {scdf['segment tree (µs)'].iloc[-1]:.1f} µs vs scan "
           f"{scdf['NumPy slice sum (µs)'].iloc[-1]:,.0f} µs at 5e5 days")

    # ---- updates: a new listing arrives -> Θ(log n), no rebuild ----
    n_upd = int(cap(2_000, ctx["n"], floor=200))
    today = n_days - 1
    t0 = time.perf_counter()
    for _ in range(n_upd):
        seg_update(tree, today, 1, 65_000.0)
    t_upd = (time.perf_counter() - t0) / n_upd
    _, t_rebuild = timed(seg_new, cnt, psum)
    print(f"{n_upd:,} new listings published one at a time: {fmt_s(t_upd)} per update "
          f"(Θ(log n) = {np.log2(n_days):.0f} levels) vs {fmt_s(t_rebuild)} for one rebuild; "
          f"n updates cost Θ(n log n), n rebuilds cost Θ(n²)\n")
    record("4", "segment tree update", f"{n_upd:,} new listings", "Θ(log n) point update",
           f"{fmt_s(t_upd)} per update vs {fmt_s(t_rebuild)} per rebuild")

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.2))
    ax[0].loglog(sdf.index, sdf["segment tree (µs)"], "o-", label="segment tree, Θ(log n)")
    ax[0].loglog(sdf.index, sdf["NumPy slice sum (µs)"], "s-", label="NumPy slice scan, Θ(range)")
    ax[0].set_xlabel("days in the query"); ax[0].set_ylabel("time per query, µs")
    ax[0].set_title("range query: flat vs linear"); ax[0].legend(fontsize=8)
    ax[1].bar(range(n_days), cnt, width=1.0, color="#4c78a8", label="listings per day")
    ax[1].axvspan(a, b, color="#f58518", alpha=0.35, label="query range")
    ax[1].set_xlabel("day index"); ax[1].set_ylabel("new listings")
    ax[1].set_title("the array behind the tree"); ax[1].legend(fontsize=8)
    ax[2].loglog(scdf.index, scdf["segment tree (µs)"], "o-", label="segment tree, Θ(log n)")
    ax[2].loglog(scdf.index, scdf["NumPy slice sum (µs)"], "s-", label="NumPy slice scan, Θ(n)")
    ax[2].set_xlabel("days on the axis (synthetic)"); ax[2].set_ylabel("time per query, µs")
    ax[2].set_title("half-axis query: where the tree wins"); ax[2].legend(fontsize=8)
    save_plot(fig, "stage4_segment_tree.png")
    return {"days": n_days, "build": t_build, "bad": bad, "sweep": sdf, "scale": scdf,
            "update": t_upd, "rebuild": t_rebuild, "query": (c, s), "mem": (mem_tree, mem_raw)}
