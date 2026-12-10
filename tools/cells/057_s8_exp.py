# ==========================================================================
#  Stage 8.4 - the experiments: how hard an LSM tree works to keep a promise
# ==========================================================================
def stage8_lsm(ctx):
    """Insert every listing in shuffled order, edit 20 % of them, and measure the three
    amplifications with and without size-tiered compaction.
    """
    n_lsm = cap(20_000, floor=400)
    lsm_df = ctx["listings"].head(n_lsm).reset_index(drop=True)
    n_lsm = len(lsm_df)                             # the sample may be smaller than the cap
    dist_codes = {name: i for i, name in enumerate(DISTRICT_NAMES)}
    all_keys = lsm_df["listing_id"].to_numpy()
    lsm_vals_all = {int(k): (float(p), float(a), int(dist_codes[d])) for k, p, a, d in
                    zip(all_keys, lsm_df["price"], lsm_df["area"], lsm_df["district"])}
    rng_lsm = np.random.default_rng(SEED + 91)

    # Four ids in five go into the store; the fifth is never written, so it stays a *genuine*
    # in-range miss - a key that the zone maps cannot prune, only a lookup can rule out.
    in_store = np.zeros(n_lsm, dtype=bool)
    in_store[rng_lsm.choice(n_lsm, size=max(1, int(0.8 * n_lsm)), replace=False)] = True
    keys_in, keys_out = all_keys[in_store], all_keys[~in_store]
    lsm_vals = {int(k): lsm_vals_all[int(k)] for k in keys_in}
    put_order = rng_lsm.permutation(keys_in)
    n_update = len(keys_in) // 5                    # 20 % of the stored keys are edited afterwards

    def lsm_run(tag, compact_at, mem_div=40):
        """Insert every row in shuffled order, then overwrite 20 % of them (price edits)."""
        lsm = lsm_new(os.path.join(DATA_DIR, f"lsm_{tag}"), mem_limit=max(8, n_lsm // mem_div),
                      compact_at=compact_at, seed=SEED)
        for k in put_order:
            lsm_put(lsm, int(k), lsm_vals[int(k)])
        final_vals = dict(lsm_vals)
        for k in put_order[:n_update]:             # an edit: newer version, older one still on disk
            v = lsm_vals[int(k)]
            final_vals[int(k)] = (round(v[0] * 1.05, 0), v[1], v[2])
            lsm_put(lsm, int(k), final_vals[int(k)])
        lsm_flush(lsm)                             # the last memtable goes to disk as well
        rows = sorted(final_vals.items())
        return lsm, final_vals, rows


    lsm_plain, vals_plain, rows_plain = lsm_run("plain", compact_at=None)
    lsm_comp, vals_comp, rows_comp = lsm_run("compact", compact_at=4)

    # ---- correctness of the read path: memtable + zone maps + blocks must return the last write ----
    probe = [int(k) for k in rng_lsm.choice(keys_in, size=min(300, len(keys_in)))]
    lsm_ok = all(lsm_get(lsm_comp, k)[0] == vals_comp[k] for k in probe)
    # misses are keys inside the key range that were never written, plus a check that a real
    # out-of-range key still costs nothing at all (every zone map prunes it)
    lsm_missing = [int(k) for k in rng_lsm.choice(keys_out, size=min(200, len(keys_out)))]
    out_of_range = [int(all_keys.max()) + 1 + i for i in range(100)]
    pruned = all(lsm_get(lsm_comp, k)[1]["files"] == 0 for k in out_of_range)

    def lsm_lookup_stats(lsm, keys):
        """Average read amplification and latency of one lookup over a batch of keys."""
        files, rows = 0, 0
        t0 = time.perf_counter()
        for k in keys:
            _, w = lsm_get(lsm, k)
            files += w["files"]
            rows += w["rows"]
        ms = (time.perf_counter() - t0) / len(keys) * 1e3
        return files / len(keys), rows / len(keys), ms

    amp = {"no compaction": lsm_amplification(lsm_plain, rows_plain),
           "4-way compaction": lsm_amplification(lsm_comp, rows_comp)}
    amp_df = pd.DataFrame({name: {"SSTables on disk": v["files"], "flushes": v["flushes"],
                                  "compactions": v["compactions"],
                                  "bytes written": v["bytes_written"] / 1e6,
                                  "logical size (MB)": v["logical"] / 1e6,
                                  "write amplification": v["write_amp"],
                                  "space amplification": v["space_amp"]}
                           for name, v in amp.items()})
    table(amp_df.round(2), index=True,
          caption=f"Stage 8: an LSM tree with and without compaction ({len(keys_in):,} rows inserted, then "
                  f"{n_update:,} edits; bytes in MB):")

    hit_stats = {name: lsm_lookup_stats(lsm, probe) for name, lsm in
                 (("no compaction", lsm_plain), ("4-way compaction", lsm_comp))}
    miss_stats = {name: lsm_lookup_stats(lsm, lsm_missing) for name, lsm in
                  (("no compaction", lsm_plain), ("4-way compaction", lsm_comp))}
    look_df = pd.DataFrame({
        "no compaction": [hit_stats["no compaction"][0], hit_stats["no compaction"][1],
                          hit_stats["no compaction"][2] * 1e3, miss_stats["no compaction"][0],
                          miss_stats["no compaction"][1], miss_stats["no compaction"][2] * 1e3],
        "4-way compaction": [hit_stats["4-way compaction"][0], hit_stats["4-way compaction"][1],
                             hit_stats["4-way compaction"][2] * 1e3, miss_stats["4-way compaction"][0],
                             miss_stats["4-way compaction"][1], miss_stats["4-way compaction"][2] * 1e3],
    }, index=["hit: SSTables opened", "hit: rows scanned", "hit: µs per lookup",
              "miss: SSTables opened", "miss: rows scanned", "miss: µs per lookup"])
    table(look_df.round(2), index=True,
          caption=f"Stage 8: read amplification per lookup ({len(probe)} hits from the store and "
                  f"{len(lsm_missing)} genuine misses - ids inside the key range that were never written):")

    print(f"the read path returns the last write for all {len(probe)} sampled keys: {lsm_ok}; a key one past "
          f"the top of the range opens no SSTable at all (zone maps pruned all {len(out_of_range)} of those "
          f"lookups: {pruned}). No compaction keeps {amp['no compaction']['files']} SSTables, 4-way compaction "
          f"keeps {amp['4-way compaction']['files']}, and a hit costs "
          f"{hit_stats['4-way compaction'][2] * 1e3:.1f} µs (compacted) against "
          f"{hit_stats['no compaction'][2] * 1e3:.1f} µs (uncompacted). The price of compaction is write "
          f"amplification {amp['4-way compaction']['write_amp']:.2f}× against "
          f"{amp['no compaction']['write_amp']:.2f}× for append-only: an update never touches an old file, so "
          f"without compaction the write cost is barely more than one row per row and the cost moves to the "
          f"read path - {miss_stats['no compaction'][0]:.1f} files opened per miss against "
          f"{miss_stats['4-way compaction'][0]:.1f}. That trade-off is the whole design of an LSM: writes are "
          f"sequential and cheap, reads are paid for with copies, and compaction is the knob in between\n")
    record("8", "LSM tree (skip-list memtable + SSTables)", f"{len(keys_in):,} inserts + {n_update:,} updates",
           "write Θ(log n) in RAM, sequential flush, compaction = k-way merge",
           f"{amp['4-way compaction']['flushes']} flushes, {amp['4-way compaction']['compactions']} compactions, "
           f"write amp {amp['4-way compaction']['write_amp']:.2f}×, space amp "
           f"{amp['4-way compaction']['space_amp']:.2f}×")
    record("8", "LSM read amplification", f"{len(probe)} hits / {len(lsm_missing)} misses",
           "1 memtable + 1 SSTable per level", f"{miss_stats['4-way compaction'][0]:.1f} files per miss "
           f"(uncompacted {miss_stats['no compaction'][0]:.1f}), {hit_stats['4-way compaction'][2] * 1e3:.1f} µs "
           f"per hit")

    return {"n": n_lsm, "n_stored": len(keys_in), "updates": n_update, "amp": amp, "hit": hit_stats,
            "miss": miss_stats, "ok": lsm_ok, "pruned": pruned, "n_probe": len(probe),
            "n_missing": len(lsm_missing), "trace": lsm_comp["trace"],
            "lsm": {"plain": lsm_plain, "compact": lsm_comp}, "mem_limit": lsm_comp["mem_limit"]}
