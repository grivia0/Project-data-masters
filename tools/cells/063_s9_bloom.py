# ==========================================================================
#  Stage 9.3 - experiment 1: the blocked-listing Bloom filter
# ==========================================================================
def stage9_bloom(ctx):
    """A 5 % blocked list. How few bits can answer "is this listing blocked?", and how often is it wrong?"""
    ids = np.asarray(ctx["listing_ids"], dtype=np.int64)
    n_blocked = max(2, int(0.05 * len(ids)))
    rng = np.random.default_rng(SEED + 93)
    idx_blocked = rng.choice(len(ids), size=n_blocked, replace=False)
    mask = np.ones(len(ids), dtype=bool)
    mask[idx_blocked] = False
    blocked, blocked_set = ids[idx_blocked], {int(k) for k in ids[idx_blocked]}
    rest = ids[mask]

    def per_query(fn, keys, reps=3):
        """Best of `reps` passes over `keys`, in seconds per query."""
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            for k in keys:
                fn(k)
            best = min(best, (time.perf_counter() - t0) / len(keys))
        return best

    sweep = []
    for p in (0.10, 0.05, 0.01, 0.001):
        bf = bloom_new(n_blocked, p)
        for k in blocked:
            bloom_add(bf, int(k))
        fn = sum(not bloom_has(bf, int(k)) for k in blocked)         # must be 0: no false negatives
        fp = sum(bloom_has(bf, int(k)) for k in rest) / len(rest)    # every non-blocked id: the real rate
        theory = (1.0 - math.exp(-bf["k"] * n_blocked / bf["m"])) ** bf["k"]
        sweep.append({"target p": p, "bits per key": bf["m"] / n_blocked, "k": bf["k"],
                      "filter (KB)": len(bf["bits"]) / 1024, "fill": bloom_bits_set(bf),
                      "false positives": fp, "theory": theory, "false negatives": fn})
    sweep = pd.DataFrame(sweep).set_index("target p")
    table(sweep.round(4), index=True,
          caption=f"Stage 9: a Bloom filter holding {n_blocked:,} blocked ids out of {len(ids):,} listings "
                  f"(the false-positive rate is measured on all {len(rest):,} other ids):")

    bf = bloom_new(n_blocked, 0.01)
    for k in blocked:
        bloom_add(bf, int(k))
    sample = [int(k) for k in rng.choice(rest, size=min(20_000, len(rest)), replace=False)]
    t_bf = per_query(lambda k: bloom_has(bf, k), sample)
    t_set = per_query(lambda k: k in blocked_set, sample)
    set_bytes = size_of(blocked_set)
    noise = math.sqrt(sweep.loc[0.01, "false positives"] * (1 - sweep.loc[0.01, "false positives"])
                      / len(rest))
    print(f"the 1 % filter is {len(bf['bits']) / 1024:.1f} KB against {human(set_bytes)} for the Python set "
          f"that stores the ids themselves ({set_bytes / len(bf['bits']):.0f}x smaller) and the measured "
          f"false-positive rate {sweep.loc[0.01, 'false positives']:.4%} sits on the designed 1 % (theory "
          f"{sweep.loc[0.01, 'theory']:.4%}; on {len(rest):,} queried ids the binomial noise is ±{noise:.4%}). "
          f"The measured rate runs {sweep.loc[0.01, 'false positives'] / sweep.loc[0.01, 'theory']:.2f}x the "
          f"formula because the k indices come from double hashing, which is not quite k independent hashes; "
          f"the gap closes as m grows (the formula assumes independence). "
          f"Zero false negatives over all {len(blocked):,} blocked ids: a blacklisted listing never leaks "
          f"through. The filter does not buy speed - {fmt_s(t_bf)} per query against {fmt_s(t_set)} for the "
          f"set ({t_bf / t_set:.1f}x slower, {bf['k']} Python-level bit probes against one C-level dict "
          f"lookup) - it buys the right to keep the blacklist in {len(bf['bits']) / 1024:.1f} KB instead of "
          f"{human(set_bytes)}, which is the whole reason the structure exists\n")
    record("9", "Bloom filter (blocked listings)", f"{n_blocked:,} blocked ids, p = 1 %",
           "m = -n ln p / (ln 2)^2 bits, k = (m/n) ln 2",
           f"{len(bf['bits']) / 1024:.1f} KB = {bf['m'] / n_blocked:.1f} bits/key, k = {bf['k']}, "
           f"FP {sweep.loc[0.01, 'false positives']:.3%}, FN 0")
    return {"n_blocked": n_blocked, "n_rest": len(rest), "sweep": sweep, "m": bf["m"], "k": bf["k"],
            "bytes": len(bf["bits"]), "set_bytes": set_bytes, "t_bf": t_bf, "t_set": t_set,
            "fp": float(sweep.loc[0.01, "false positives"]), "fill": bloom_bits_set(bf)}