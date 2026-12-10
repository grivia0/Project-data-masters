# ==========================================================================
#  Stage 9.4 - experiment 2: Count-Min on 20 district keys and 50 000 listing keys
# ==========================================================================
def stage9_cm(ctx):
    """The same sketch twice: where the exact dictionary wins (20 keys) and where the sketch wins (50 000)."""
    views = ctx["views"]
    n_events = min(cap(N, floor=20_000), len(views))
    listing_id = views["listing_id"].to_numpy(dtype=np.int64)[:n_events]
    dist_codes = {name: i for i, name in enumerate(DISTRICT_NAMES)}
    code_of_listing = np.array([dist_codes[d] for d in ctx["district_of_listing"]], dtype=np.int32)
    lookup = np.zeros(int(np.max(ctx["listing_ids"])) + 1, dtype=np.int32)
    lookup[np.asarray(ctx["listing_ids"], dtype=np.int64)] = code_of_listing
    districts = lookup[listing_id]                    # the district of every viewed listing, one pass

    t0 = time.perf_counter()
    exact_d, exact_l = Counter(districts.tolist()), Counter(listing_id.tolist())
    t_exact = time.perf_counter() - t0
    mem_d, mem_l = size_of(exact_d), size_of(exact_l)

    # ---- districts: 20 keys, so the dictionary is the right tool ---------------------------
    sk_d = cm_new(depth=4, width=2048)
    for c in districts.tolist():
        cm_add(sk_d, c)
    est_d = {c: cm_query(sk_d, c)[0] for c in range(len(DISTRICT_NAMES))}
    err_d = {c: est_d[c] - exact_d.get(c, 0) for c in est_d}
    order_d = sorted(est_d, key=lambda c: -est_d[c])
    order_true = [c for c, _ in exact_d.most_common()]

    # ---- listings: 50 000 keys, where megabytes of dictionary become kilobytes of counters --
    sk_l = cm_new(depth=4, width=8192)
    t_cm_l = 0.0
    t0 = time.perf_counter()
    for k in listing_id.tolist():
        cm_add(sk_l, k)
    t_cm_l = time.perf_counter() - t0
    keys = np.asarray(ctx["listing_ids"], dtype=np.int64)
    t0 = time.perf_counter()
    est_l = {int(k): cm_query(sk_l, int(k))[0] for k in keys}
    t_query_l = time.perf_counter() - t0
    err_l = {k: v - exact_l.get(k, 0) for k, v in est_l.items() if exact_l.get(k, 0)}
    abs_err = np.array([abs(v) for v in err_l.values()])
    top_true = [k for k, _ in exact_l.most_common(10)]
    top_est = sorted(est_l, key=lambda k: -est_l[k])[:10]
    eps = math.e / sk_l["w"]
    bound = eps * n_events

    ratio = mem_l / cm_bytes(sk_l)
    mem_txt = (f"{ratio:.0f}x less memory" if ratio >= 1 else
               f"{1 / ratio:.1f}x MORE memory - the 4x8192 counters are already bigger than the "
               f"{len(exact_l):,} keys they hold, so at this size the dictionary would have been fine")
    print(f"Count-Min over {n_events:,} events. For the {len(exact_d)} districts the sketch needs "
          f"{cm_bytes(sk_d) / 1024:.0f} KB where the exact Counter needs {human(mem_d)}: the dictionary wins, "
          f"because 20 keys is not a streaming problem - a sketch is a tool for cardinality, not for "
          f"small domains. Over the {len(exact_l):,} listings the same 4 rows take "
          f"{cm_bytes(sk_l) / 1024:.0f} KB against {human(mem_l)} ({mem_txt}) and "
          f"still recover {len(set(top_true) & set(top_est))}/10 of the top-10 heavy hitters. Every list "
          f"estimate is an over-estimate: mean +{abs_err.mean():.1f}, max +{abs_err.max():.0f} against the "
          f"theoretical ε·N = {bound:.0f} (ε = e/w = {eps:.2e}, 1-δ = {1 - math.exp(-sk_l['d']):.1%}), so a "
          f"count is never under-reported; the districts are ranked "
          f"{'identically' if order_d == order_true else 'differently'} by the sketch and by the exact "
          f"count. Feeding the sketch costs {fmt_s(t_cm_l)} where both Counters cost {fmt_s(t_exact)} "
          f"({t_cm_l / t_exact:.1f}x), and reading all {len(keys):,} estimates costs {fmt_s(t_query_l)}\n")
    record("9", "Count-Min sketch (view counts)", f"{n_events:,} events, 20 districts + "
                                                  f"{len(exact_l):,} listings",
           "error ≤ εN with prob. 1-δ, never under-estimates",
           f"{cm_bytes(sk_l) / 1024:.0f} KB vs {human(mem_l)} exact ({mem_txt}), max "
           f"over-estimate +{abs_err.max():.0f} (bound {bound:.0f}), "
           f"{len(set(top_true) & set(top_est))}/10 of the top-10 kept")
    return {"n_events": n_events, "exact_d": exact_d, "est_d": est_d, "err_d": err_d, "order_d": order_d,
            "mem_d": mem_d, "cm_d": cm_bytes(sk_d), "mem_l": mem_l, "cm_l": cm_bytes(sk_l),
            "abs_err": abs_err, "bound": bound, "eps": eps, "top_true": top_true, "top_est": top_est,
            "exact_l": exact_l, "est_l": est_l, "n_distinct_l": len(exact_l), "t_cm_l": t_cm_l,
            "t_exact": t_exact, "t_query_l": t_query_l}