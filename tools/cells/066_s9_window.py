# ==========================================================================
#  Stage 9.6 - experiment 4: the sliding window ("trending in the last 6 hours")
# ==========================================================================
def stage9_window(ctx):
    """Incremental deque against recompute-from-scratch, on the same time-ordered stream."""
    views = ctx["views"]
    n_events = min(cap(N, floor=20_000), len(views))
    ts = pd.to_datetime(views["time"]).to_numpy("datetime64[s]").astype(np.int64)[:n_events]
    order = np.argsort(ts, kind="stable")              # a stream *arrives* ordered; the sort simulates that
    times = ts[order]
    listing = views["listing_id"].to_numpy(dtype=np.int64)[:n_events][order]
    times_py, listing_py = times.tolist(), listing.tolist()

    width = 6 * 3600                                   # "trending in the last 6 hours"
    n_cp = min(200, n_events)
    cps = sorted(set(np.linspace(0, n_events - 1, n_cp).astype(int).tolist()) | {n_events - 1})

    t0 = time.perf_counter()
    snaps = window_incremental(times_py, listing_py, width, cps)
    t_inc = time.perf_counter() - t0

    t0 = time.perf_counter()
    naive = [window_recompute(times, listing, width, i) for i in cps]
    t_naive = time.perf_counter() - t0
    same = all(a == b for a, b in zip(snaps, naive))    # the two algorithms must agree exactly

    # ---- the naive cost is Θ(window): same code, thirty times the window -------------------
    wide = 30 * 24 * 3600
    wcps = cps[-20:]
    t0 = time.perf_counter()
    for i in wcps:
        window_recompute(times, listing, wide, i)
    t_naive_wide = (time.perf_counter() - t0) / len(wcps)
    lo = int(np.searchsorted(times, times[-1] - wide, side="left"))
    wide_counts = Counter(listing[lo:].tolist())
    mem_wide = size_of(wide_counts)

    # ---- bounded memory: the same window kept in bucketed Count-Min sketches --------------
    t0 = time.perf_counter()
    buckets = window_cm_run(times, listing, width, bucket_len=600, depth=4, width_cm=512)
    t_cm = time.perf_counter() - t0
    live = snaps[-1]
    top_exact = [k for k, _ in top_k(live, 5)]
    candidates = [k for k, _ in top_k(live, 50)]
    top_cm = sorted(candidates, key=lambda k: (-window_cm_estimate(buckets, k), k))[:5]
    cm_est = {k: window_cm_estimate(buckets, k) for k in candidates}
    over = [cm_est[k] - live[k] for k in candidates]
    cm_mem = len(buckets) * 4 * 512 * 4

    per6 = t_naive / len(cps)
    print(f"one incremental pass over {n_events:,} events costs {fmt_s(t_inc)} "
          f"({t_inc / n_events * 1e6:.2f} µs per event) and gives {len(cps)} trend snapshots that match "
          f"recompute-from-scratch exactly ({same}). The naive version pays {fmt_s(per6)} per query on a "
          f"6-hour window and {fmt_s(t_naive_wide)} per query on a month-wide one: the same code, a "
          f"{wide / width:.0f}x wider window, {t_naive_wide / per6:.0f}x the cost - while the incremental "
          f"pass costs the same for both, because an event enters and leaves the deque once. Even so, the "
          f"naive query only loses when it is asked often: {len(cps)} month-wide queries cost "
          f"{fmt_s(len(cps) * t_naive_wide)} against {fmt_s(t_inc)} for the incremental stream, and a "
          f"dashboard that refreshes every 10 s for one day asks 8 640 times, rewriting "
          f"{fmt_s(8_640 * t_naive_wide)} of counting where one pass has already answered every one of them. "
          f"Bounded memory costs accuracy: 36 ten-minute buckets of 4x512 "
          f"Count-Min counters ({cm_mem / 1024:.0f} KB) keep {len(set(top_exact) & set(top_cm))}/5 of the "
          f"trending listings and over-estimate their counts by at most {max(over)} (the exact 6-hour "
          f"dictionary holds {len(live):,} live keys; the month-wide one holds {len(wide_counts):,} and "
          f"{human(mem_wide)}). Trending now: "
          f"{', '.join(f'listing {k} ({v} views)' for k, v in top_k(live, 5))}\n")
    record("9", "Sliding window (trending)", f"{n_events:,} events, 6-hour window",
           "Θ(1) amortised per event, Θ(window) per naive query",
           f"{fmt_s(t_naive / len(cps))} per naive query vs {fmt_s(t_inc / n_events)} per event "
           f"incrementally, identical answers; CM window 4x512x36 counters, "
           f"{len(set(top_exact) & set(top_cm))}/5 top-5 kept")
    return {"n_events": n_events, "width": width, "n_cp": len(cps), "t_inc": t_inc, "t_naive": t_naive,
            "t_naive_wide": t_naive_wide, "same": same, "live": live, "top": top_k(live, 5),
            "top_cm": top_cm, "cm_est": cm_est, "cm_mem": cm_mem, "mem_wide": mem_wide,
            "n_wide": len(wide_counts), "over": over, "t_cm": t_cm, "n_live": len(live)}