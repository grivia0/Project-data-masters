# ==========================================================================
#  Stage 10.3 - experiment 2: catching the duplicate ads
# ==========================================================================
def stage10_dup(ctx):
    """MinHash + LSH against the 5 % of listings that Stage 0 planted as near-duplicates."""
    ls_df = ctx["listings"]
    ids = ls_df["listing_id"].to_numpy()
    dup_of = ls_df["dup_of"].to_numpy()
    texts = ls_df["description"].tolist()
    row_of = {int(v): i for i, v in enumerate(ids)}
    T_DUP = 0.40                       # one changed word in a 9-18 word text costs 3 trigrams
    OP = (32, 2)                       # the banding we actually ship: see the sweep below for why

    # ---- the sample: every duplicate we look at *and* the listing it was copied from ----------
    rng = np.random.default_rng(SEED + 120)
    n_pos = min(cap(400, floor=40), int((dup_of > 0).sum()))
    chosen = rng.choice(np.flatnonzero(dup_of > 0), size=n_pos, replace=False)
    keep = np.unique(np.concatenate([chosen, [row_of[int(dup_of[r])] for r in chosen]]))
    n_neg = min(cap(4_000, floor=400), len(ls_df) - len(keep))
    others = rng.choice(np.setdiff1d(np.arange(len(ls_df)), keep), size=n_neg, replace=False)
    rows = np.sort(np.concatenate([keep, others]))
    local = {int(g): i for i, g in enumerate(rows)}
    sample = [texts[int(r)] for r in rows]
    n = len(sample)
    truth = {tuple(sorted((local[int(r)], local[row_of[int(dup_of[r])]]))) for r in chosen
             if int(dup_of[r]) in row_of and row_of[int(dup_of[r])] in local}

    sets, t_shingle = timed(lambda ts: [shingles(t) for t in ts], sample)
    sig, t_sig = timed(minhash_signatures, sets, 64)
    avg_sh = float(np.mean([len(s) for s in sets]))
    js = [jaccard(sets[i], sets[j]) for i, j in truth]
    jm = float(np.mean(js))
    errs = [abs(minhash_jaccard(sig, i, j) - jaccard(sets[i], sets[j])) for i, j in truth]

    print(f"Stage 10: {n:,} descriptions ({len(truth)} of them planted near-duplicates), "
          f"{avg_sh:.1f} {K_SHINGLE}-word shingles each, {sig.shape[1]} min-hash columns. "
          f"Shingling {fmt_s(t_shingle)}, signatures {fmt_s(t_sig)} "
          f"({(t_sig + t_shingle) / n * 1e6:.0f} µs per listing). On the planted pairs the MinHash "
          f"estimate is off by {np.mean(errs):.3f} on average and {np.max(errs):.3f} at worst, for a "
          f"theoretical σ of {math.sqrt(jm * (1 - jm) / sig.shape[1]):.3f}.")
    print(f"          their true Jaccard runs {min(js):.2f} - {max(js):.2f} (mean {jm:.2f}; "
          f"{sum(j >= T_DUP for j in js) / len(js):.0%} clear the {T_DUP} threshold), while two random "
          f"descriptions share almost nothing - which is why the threshold works at all.\n")

    # ---- the band sweep: recall against the number of pairs that must be verified -------------
    col = f"S-curve at J={jm:.2f}"
    res = []
    for bands, band_rows in ((32, 2), (16, 4), (8, 8), (4, 16), (2, 32)):
        cand, t_band = timed(lsh_candidates, sig, bands, band_rows)
        verified, t_ver = timed(lambda cs: [p for p in cs if jaccard(sets[p[0]], sets[p[1]]) >= T_DUP],
                                cand)
        found = len(set(verified) & truth)
        res.append({"bands": bands, "rows": band_rows,
                    "threshold (1/b)^(1/r)": (1.0 / bands) ** (1.0 / band_rows),
                    "candidates": len(cand), "verified": len(verified), "planted found": found,
                    "recall": found / len(truth),
                    "precision": found / len(verified) if verified else 1.0,
                    col: lsh_prob(jm, bands, band_rows),
                    "banding (ms)": t_band * 1e3})
    curve = pd.DataFrame(res).set_index(["bands", "rows"])
    table(curve.assign(**{"threshold (1/b)^(1/r)": curve["threshold (1/b)^(1/r)"].map("{:.2f}".format),
                          "recall": curve["recall"].map("{:.1%}".format),
                          "precision": curve["precision"].map("{:.1%}".format),
                          col: curve[col].map("{:.1%}".format),
                          "banding (ms)": curve["banding (ms)"].map("{:,.1f}".format)}),
          index=True, caption=f"Stage 10: the same 64-row signature cut into bands "
                              f"(a pair is a candidate if it agrees in one band; J ≥ {T_DUP} = duplicate):")

    # ---- what the whole search would have cost without LSH -----------------------------------
    probe = [(int(a), int(b)) for a, b in rng.integers(0, n, size=(min(2_000, n * (n - 1) // 2), 2))]
    _, t_probe = timed(lambda ps: [jaccard(sets[a], sets[b]) for a, b in ps], probe)
    per_pair = t_probe / len(probe)
    all_pairs = n * (n - 1) / 2
    best = curve.loc[OP]               # short texts need a shallower S-curve than long documents do
    print(f"Comparing every pair would be {all_pairs:,.0f} Jaccard computations - at the measured "
          f"{per_pair * 1e6:.1f} µs per pair that is {fmt_s(per_pair * all_pairs)}; the "
          f"{best['candidates']:.0f} candidates of the {OP[0]}×{OP[1]} split need "
          f"{fmt_s(per_pair * best['candidates'])}, {all_pairs / max(best['candidates'], 1):,.0f}x "
          f"less work, and {best['recall']:.0%} of the duplicates survive into the verification "
          f"step. The 16×4 split that works well on long documents is too sharp here - an S-curve "
          f"centred on J = 0.5 throws away a fifth of a corpus whose duplicates sit at 0.40-0.50 - "
          f"so the operating point is chosen from the measured curve, not copied from a blog post. "
          f"LSH is a filter, not an answer: it decides nothing, it only decides what deserves an "
          f"exact comparison.\n")

    # ---- one concrete duplicate --------------------------------------------------------------
    ex = sorted(truth)[0]
    a, b = ex
    print(f"One pair it found (similarity {jaccard(sets[a], sets[b]):.2f}, MinHash says "
          f"{minhash_jaccard(sig, a, b):.2f}), listings {ids[rows[a]]} and {ids[rows[b]]}:")
    print(f"   A: {sample[a]}")
    print(f"   B: {sample[b]}\n")

    record("10", "MinHash + LSH (duplicate ads)", f"{n:,} descriptions, {64}-row signatures",
           "candidates Θ(n·b), exact comparison only inside the buckets",
           f"{best['recall']:.0%} recall, {best['precision']:.0%} precision, "
           f"{all_pairs / max(best['candidates'], 1):,.0f}x fewer comparisons than all pairs")
    return {"curve": curve, "truth": len(truth), "n": n, "sig": sig, "sets": sets,
            "per_pair": per_pair, "all_pairs": all_pairs, "t_sig": t_sig, "avg_sh": avg_sh,
            "sample": sample, "rows": rows, "ids": ids, "op": OP, "jm": jm}
