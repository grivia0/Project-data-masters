# ==========================================================================
#  Stage 5.1 - where the portal uses a priority queue
# ==========================================================================
def stage5_apps(ctx):
    listings, views = ctx["listings"], ctx["views"]
    addr = dict(zip(listings["listing_id"].tolist(), listings["address"].tolist()))
    median_price = listings.groupby("district")["price"].median().to_dict()

    # ---- 1. the 10 most viewed listings: one pass to count, then a min-heap of size 10 ----
    view_lids = views["listing_id"].tolist()
    counts = Counter(view_lids)
    _, t_count = median_time(lambda: Counter(view_lids), repeat=3)
    (top_heap, _), t_top = timed(lambda: topk_stream(((c, lid) for lid, c in counts.items()), 10))
    n_stream = len(counts)
    top_sorted, t_sort = timed(lambda: sorted(((c, lid) for lid, c in counts.items()),
                                              reverse=True)[:10])
    heap_res = sorted(top_heap, reverse=True)
    assert heap_res == top_sorted, "the heap must reproduce the full sort"
    df = pd.DataFrame([{"views": c, "listing_id": lid, "address": addr[lid][:52]}
                       for c, lid in heap_res])
    table(df, index=True,
          caption=f"Stage 5: top-10 of {n_stream:,} listings by views - heap Θ(n log k) in "
                  f"{fmt_s(t_top)}, full sort Θ(n log n) in {fmt_s(t_sort)}, counting {fmt_s(t_count)}:")
    record("5", "binary heap (top-k stream)", f"top 10 of {n_stream:,} listings",
           "Θ(n log k) time, Θ(k) memory vs Θ(n log n) and Θ(n) for a sort",
           f"{fmt_s(t_top)} vs {fmt_s(t_sort)} for the full sort - same result, 10 keys in memory")

    # ---- 2. urgent moderation: a priority queue ordered by the price deviation from the district ----
    listings = listings.assign(deviation=(listings["price"] /
                                         listings["district"].map(median_price)).round(2))
    urgent = heap_build([(-dev, lid) for dev, lid in
                         zip(listings["deviation"].tolist(), listings["listing_id"].tolist())])
    worst = [heap_pop(urgent) for _ in range(5)]
    print(f"urgent moderation queue: {len(listings):,} listings in a heap, the 5 most suspicious "
          f"(highest price / district median):")
    for neg_dev, lid in worst:
        row = listings.loc[listings["listing_id"] == lid].iloc[0]
        print(f"  {row['address'][:58]:60s} {row['price']:>9,} USD  = {-neg_dev:.2f}× the district median")
    print(f"  ... popping the maximum of {len(listings):,} keys: Θ(log n) per item, "
          f"a sorted list would cost Θ(n log n) up front\n")
    record("5", "binary heap (priority queue)", "the 5 most suspicious listings out of n",
           "Θ(n) build + Θ(k log n) pops", f"Θ(n) build of {len(listings):,} keys, 5 pops")

    # ---- 3. a budget-aware shortlist: the 5 cheapest matching flats, streamed ----
    flat = listings[listings["type"].eq("flat")]
    budget = float(np.percentile(flat["price"], 20))
    cand = flat[flat["price"] <= budget]
    cheap, n_cand = topk_stream(((p, lid) for p, lid in zip(cand["price"].tolist(),
                                                            cand["listing_id"].tolist())), 5)
    print(f"shortlist: {n_cand:,} flats at or below {budget:,.0f} USD (the 20th percentile) -> "
          f"the 5 cheapest, found with a heap of size 5:")
    for p, lid in sorted(cheap):
        print(f"  {addr[lid][:58]:60s} {p:>9,} USD")
    print()
    record("5", "binary heap (shortlist)", f"5 cheapest of {n_cand:,} candidate flats",
           "Θ(n log k), k = 5", f"one pass over {n_cand:,} rows, 5 keys kept in memory")
    return ctx