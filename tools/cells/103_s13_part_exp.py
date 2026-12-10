# ==========================================================================
#  Stage 13.3 experiment - partitioning: hash vs range, and what skew costs
# ==========================================================================
def stage13_partition(ctx):
    """Eight partitions of the listing table three ways (hash on price, range on price, hash on district),
    then the same eight partitions of the view log - where one district owns a quarter of the rows - with and
    without salting."""
    listings = ctx["listings"]
    views = ctx["views"]
    parts = 8
    district_of = dict(zip(listings["listing_id"].to_numpy(), ctx["district_of_listing"]))
    n_v = int(min(cap(400_000, ctx["n"], floor=20_000), len(views)))
    lid = views["listing_id"].to_numpy()[:n_v]

    # ---- 1. the listing table: a numeric key, so both ways are possible ----
    prices = listings["price"].to_numpy(dtype=float)
    keyed = partition_hash([f"{p:.0f}" for p in prices], parts)          # the key must be a string for poly_hash
    ranged = partition_range(prices.tolist(), parts)
    by_district = partition_hash(ctx["district_of_listing"].tolist(), parts)
    pdf = pd.DataFrame([
        {"partitioning": "hash on price", **partition_skew(keyed)},
        {"partitioning": "range on price", **partition_skew(ranged)},
        {"partitioning": "hash on district", **partition_skew(by_district)},
    ]).set_index("partitioning")
    table(pdf.round(3), index=True,
          caption=f"Stage 13: {len(listings):,} listings into {parts} partitions. Hashing a *continuous* key is "
                  f"close to perfect; hashing a *categorical* one is not, because a category either fits a "
                  f"bucket or does not - 20 districts over 8 buckets cannot be even, and the district that owns "
                  f"a quarter of the catalogue owns a quarter of one bucket")

    # ---- 2. the view log keyed by district: the Zipf skew, before and after salting ----
    keys = [district_of[int(i)] for i in lid]
    plain = partition_hash(keys, parts)
    salt_rng = np.random.default_rng(SEED + 131)
    salts = salt_rng.integers(0, 4, len(keys))                    # 4 sub-keys per hot key
    salted = partition_hash([f"{k}#{s}" for k, s in zip(keys, salts)], parts)
    pl, sa = partition_skew(plain), partition_skew(salted)
    sdf = pd.DataFrame([
        {"partitioning": "hash on district", **pl},
        {"partitioning": "hash on district + salt 0-3", **sa},
    ]).set_index("partitioning")
    table(sdf.round(3), index=True,
          caption=f"Stage 13: {n_v:,} view rows into {parts} reducers by district. One district owns "
                  f"{pl['hot share']:.1%} of the rows, so one reducer does "
                  f"{pl['skew (max/mean)']:.1f}× the average work while the other seven wait "
                  f"for it - the job finishes when the *slowest* reducer does. Salting splits the hot key into "
                  f"sub-keys, which balances the reducers and costs a second pass to add the pieces back up")
    record("13", "Partitioning (hash / range) + salting",
           f"{n_v:,} view rows into {parts} reducers",
           "Θ(N) to route; balance = max bucket / mean bucket",
           f"district hash skews {pl['skew (max/mean)']:.2f}× (one key owns {pl['hot share']:.1%}), salting brings "
           f"it to {sa['skew (max/mean)']:.2f}×; range on price holds "
           f"{pdf.loc['range on price', 'skew (max/mean)']:.2f}×")
    return {"parts": parts, "table": pdf, "skew": sdf, "plain": pl, "salted": sa, "n_v": n_v,
            "n_listings": len(listings), "bucket_sizes": [len(b) for b in plain],
            "salted_sizes": [len(b) for b in salted]}


part = stage13_partition(ctx)
