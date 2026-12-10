# ==========================================================================
#  Stage 6.1 - correctness, comparison counts against the model, stability
# ==========================================================================
def sort_keys(ctx, n):
    """The key this stage sorts on: price per m² in USD, taken from the real listings.

    The rows of `listings` were shuffled when they were generated, so any prefix is already a random
    sample; when n is larger than the table the array is tiled, which keeps the distribution."""
    L = ctx["listings"]
    ppm = np.rint(L["price"].to_numpy(dtype=float) / L["area"].to_numpy(dtype=float) * 100.0) / 100.0
    return ppm[:n] if n <= ppm.size else np.resize(ppm, n)


MODEL = {}          # filled in stage6_counts: name -> (model string, model value)


def stage6_counts(ctx):
    """Validate all sorts, then measure the comparison counts on random and on sorted input."""
    n = int(cap(2_000, ctx["n"], floor=400))
    ppm = sort_keys(ctx, n)
    ref = sorted(ppm)
    print(f"Stage 6: n = {n:,} listings, key = price per m² "
          f"({ppm.min():,.0f} - {ppm.max():,.0f} USD/m²)\n")

    # ---- 1. every hand-written sort must produce exactly the order sorted() produces ----
    ok_all = True
    for name, fn in SORTS:
        ok_all = ok_all and list(fn(list(ppm))) == ref
    ok_all = ok_all and list(quick3_sort(list(ppm))) == ref
    ints = [int(round(v * 100)) for v in ppm]
    ok_all = ok_all and radix_sort(ints) == sorted(ints)
    print(f"all {len(SORTS)} comparison sorts, the 3-way quick sort and the radix sort reproduce "
          f"sorted(): {ok_all}\n")
    n_distinct = len(set(ppm.tolist()))
    print(f"the key has {n_distinct:,} distinct values in {n:,} rows; quick sort behaves differently on "
          f"duplicate keys, which is why the recursion experiment below quantises the price into the "
          f"10-USD buckets the site actually filters on\n")

    # ---- 2. comparison counts vs the theoretical model, random input ----
    nlogn = n * np.log2(n)
    model = {"insertion": ("≈n²/4", n * n / 4),
             "selection": ("n(n−1)/2", n * (n - 1) / 2),
             "bubble": ("≈n²/2", n * n / 2),
             "shell": ("≈n^1.3", n ** 1.3),
             "merge": ("n·log₂n − n", nlogn - n),
             "quick (median3)": ("≈1.39·n·log₂n", 1.39 * nlogn),
             "heap": ("≈2·n·log₂n", 2.0 * nlogn)}
    MODEL.update(model)
    rows = []
    for name, fn in SORTS:
        cnt = [0]
        fn(list(ppm), cnt)
        rows.append({"sort": name, "comparisons": cnt[0], "model": model[name][0],
                     "measured / model": cnt[0] / model[name][1]})
    cdf = pd.DataFrame(rows).set_index("sort")
    disp = cdf.copy()
    disp["comparisons"] = disp["comparisons"].map(lambda v: f"{v:,.0f}")
    disp["measured / model"] = disp["measured / model"].map(lambda v: f"{v:.2f}")
    table(disp, index=True, caption=f"Stage 6: comparisons on {n:,} random keys:")
    quad = cdf.loc["selection", "comparisons"]
    print(f"the three quadratic sorts do {quad:,.0f} comparisons at n = {n:,}; merge does "
          f"{cdf.loc['merge', 'comparisons']:,.0f} - {quad / cdf.loc['merge', 'comparisons']:,.0f}× fewer, "
          f"which is the whole point of Θ(n log n)\n")

    # ---- 3. the best case: input that is already sorted ----
    srt = sorted(ppm)
    best = []
    for label, fn in (("insertion", ins_sort), ("bubble (early exit)", bub_sort),
                      ("selection", sel_sort), ("merge", merge_sort),
                      ("quick, median-of-3", quick_sort),
                      ("quick, first element", lambda a, c=None: quick_sort(a, c, "first"))):
        cnt = [0]
        try:
            fn(list(srt), cnt)
            comp = float(cnt[0])
        except RecursionError:
            comp = float("nan")                     # Θ(n) deep recursion -> the interpreter gives up
        best.append({"sort": label, "comparisons": comp, "per element": comp / n})
    bdf = pd.DataFrame(best).set_index("sort")
    bdisp = bdf.copy()
    bdisp["comparisons"] = bdisp["comparisons"].map(
        lambda v: "RecursionError" if pd.isna(v) else f"{v:,.0f}")
    bdisp["per element"] = bdisp["per element"].map(
        lambda v: "—" if pd.isna(v) else f"{v:,.1f}")
    table(bdisp, index=True, caption=f"Stage 6: the same {n:,} keys, already sorted:")
    qi = cdf.loc["quick (median3)", "comparisons"]
    qfirst = bdf.loc["quick, first element", "comparisons"]
    qf_txt = "RecursionError (the stack goes Θ(n) deep - the next cell measures it)" if pd.isna(qfirst) \
        else f"{qfirst:,.0f} comparisons"
    print(f"on sorted input insertion sort needs {bdf.loc['insertion', 'comparisons']:,.0f} comparisons "
          f"instead of {cdf.loc['insertion', 'comparisons']:,.0f} - Θ(n) instead of Θ(n²), and that is why "
          f"every real sort starts with an insertion pass over short nearly-sorted runs. Quick sort with a "
          f"first-element pivot does the opposite: {qf_txt}, against the "
          f"{qi:,.0f} that median-of-3 spends on random keys\n")

    # ---- 4. stability: the relative order of equal keys must survive ----
    ties = (ppm // 10).astype(np.int64)              # 10-USD buckets -> plenty of equal keys
    stab = [{"sort": name, "equal keys reordered": stability_of(fn, list(ties))}
            for name, fn in SORTS]
    sdf = pd.DataFrame(stab).set_index("sort")
    sdf["stable"] = sdf["equal keys reordered"] == 0
    table(sdf, index=True, caption=f"Stage 6: stability on {n:,} keys with ties "
                                   f"({len(set(ties.tolist())):,} distinct values in {n:,} keys):")
    stable_names = ", ".join(sdf.index[sdf["stable"]].tolist())
    print(f"stable: {stable_names}. The rest reorder equal keys, which a user sees as \"newest first\" "
          f"breaking inside a price bucket; the radix sort is stable by construction (each digit pass is "
          f"a stable counting sort)\n")

    record("6", "insertion sort", f"n = {n:,}: random vs sorted input",
           "Θ(n²) comparisons, Θ(n) on sorted input",
           f"{cdf.loc['insertion', 'comparisons']:,.0f} vs "
           f"{bdf.loc['insertion', 'comparisons']:,.0f} comparisons")
    record("6", "merge / quick / heap sort", f"n = {n:,}, random keys", "Θ(n log n) comparisons",
           f"merge {cdf.loc['merge', 'comparisons']:,.0f}, "
           f"quick {cdf.loc['quick (median3)', 'comparisons']:,.0f}, "
           f"heap {cdf.loc['heap', 'comparisons']:,.0f}")
    record("6", "stability", f"{n:,} keys, {len(set(ties.tolist())):,} distinct values",
           "insertion/bubble/merge/radix stable", f"stable: {stable_names}")
    return {"n": n, "checked": bool(ok_all), "counts": cdf, "sorted_input": bdf, "stability": sdf}