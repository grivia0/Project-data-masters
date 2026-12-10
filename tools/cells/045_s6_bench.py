# ==========================================================================
#  Stage 6.2 - wall-clock scaling, recursion depth and the pivot choice
# ==========================================================================
def stage6_bench(ctx):
    """Time every sort over two size families, then measure how deep the recursive ones go."""
    n_fast = int(cap(80_000, ctx["n"], floor=4_000))
    n_slow = int(cap(4_000, ctx["n"], floor=400))
    sizes_fast = sorted({max(500, n_fast * k // 8) for k in (1, 2, 4, 8)})
    sizes_slow = sorted({max(100, n_slow * k // 8) for k in (1, 2, 4, 8)})
    fast = [("shell", shell_sort), ("merge", merge_sort), ("quick (median3)", quick_sort),
            ("heap", heap_sort)]
    slow = [(name, dict(SORTS)[name]) for name in QUADRATIC]
    rows = []
    for n in sizes_fast + [n for n in sizes_slow if n not in sizes_fast]:
        keys = sort_keys(ctx, n).tolist()
        row = {"n": n}
        family = fast if n in sizes_fast else slow
        for name, fn in family:
            _, sec = timed(fn, list(keys))                  # single run: these are seconds, not µs
            row[name] = sec * 1e3
        if n in sizes_fast:
            _, sec = timed(sorted, keys)
            row["sorted() (C timsort)"] = sec * 1e3
            _, sec = timed(radix_sort, [int(v * 100) for v in keys])
            row["radix"] = sec * 1e3
        rows.append(row)
    bdf = pd.DataFrame(rows).set_index("n").sort_index()
    bdf = bdf[[c for c in ("insertion", "selection", "bubble", "shell", "merge",
                           "quick (median3)", "heap", "sorted() (C timsort)", "radix")
               if c in bdf.columns]]
    disp = bdf.copy()
    for c in disp.columns:
        disp[c] = disp[c].map(lambda v: "—" if pd.isna(v) else f"{v:,.1f}")
    table(disp, index=True, caption="Stage 6: milliseconds per sort (single run per point):")
    top = bdf.dropna(how="all")
    print(f"at n = {bdf.index[-1]:,} quick sort takes "
          f"{top['quick (median3)'].iloc[-1]:,.0f} ms against {top['sorted() (C timsort)'].iloc[-1]:,.0f} ms "
          f"for sorted(), and radix sort {top['radix'].iloc[-1]:,.0f} ms: the hand-written Θ(n log n) "
          f"sorts lose to Timsort by a constant factor of C against Python, not by complexity\n")
    return bdf


# ==========================================================================
#  Stage 6.3 - recursion analysis: how deep does a recursive sort actually go?
# ==========================================================================
def stage6_depth(ctx):
    """Measure the recursion depth of merge sort and of quick sort under four pivot regimes.

    The key is price per m² **quantised to 10-USD buckets** - the price filter the site shows - so that
    duplicate keys exist at every scale and the duplicate-key behaviour of the partition is visible."""
    def quantise(vals, step=10.0):
        return [round(v / step) * step for v in vals]

    n_max = int(cap(64_000, ctx["n"], floor=1_000))
    sizes = sorted({max(250, n_max * k // 8) for k in (1, 2, 4, 8)})
    rows = []
    for n in sizes:
        rnd_keys = quantise(sort_keys(ctx, n).tolist())
        srt_keys = sorted(rnd_keys)
        small = srt_keys[:min(n, 900)]                 # below Python's 1 000-frame limit
        rows.append({"n": n, "distinct keys": len(set(rnd_keys)),
                     "merge (random)": merge_sort_depth(rnd_keys),
                     "quick median3 (random)": quick_sort_depth(rnd_keys),
                     "quick 3-way (random)": quick3_sort_depth(rnd_keys),
                     "quick first (random)": quick_sort_depth(rnd_keys, "first"),
                     "quick median3 (sorted)": quick_sort_depth(srt_keys),
                     "quick first (sorted, n≤900)": quick_sort_depth(small, "first"),
                     "quick tail-elim (sorted)": quick_sort_depth(srt_keys, tail=True)})
    ddf = pd.DataFrame(rows).set_index("n")
    ddf["⌈log₂n⌉ + 1"] = np.ceil(np.log2(ddf.index.to_numpy(dtype=float))).astype(int) + 1
    table(ddf, index=True, caption="Stage 6: recursion depth actually reached (frames on the stack), "
                                   "key = price per m² in 10-USD buckets:")
    big = ddf.index[-1]
    sat = int(sys.getrecursionlimit())
    d_big = int(ddf["distinct keys"].iloc[-1])
    print(f"merge sort stops at {ddf['merge (random)'].iloc[-1]} frames for n = {big:,} = ⌈log₂n⌉ + 1, "
          f"so 20 frames at n = 10⁶. Lomuto's quick sort with median-of-3 needs "
          f"{ddf['quick median3 (random)'].iloc[-1]} frames - it does not grow with log₂n = "
          f"{int(np.log2(big))} but with the size of the duplicate runs, because a `a[j] < pivot` split "
          f"sends every key equal to the pivot to the same side and peels one element off per level: with "
          f"d = {d_big:,} distinct values in {big:,} keys the stack reaches "
          f"{ddf['quick median3 (random)'].iloc[-1]} and would reach n if the pivot fell inside a single "
          f"big run. The 3-way partition puts the equals in the middle and never touches them again: "
          f"{ddf['quick 3-way (random)'].iloc[-1]} frames, i.e. Θ(log d). A first-element pivot on "
          f"sorted input is the textbook pathological case - the depth reaches "
          f"{ddf['quick first (sorted, n≤900)'].iloc[-1]} at n = 900, i.e. Θ(n), and anything larger "
          f"saturates at Python's {sat}-frame limit and raises RecursionError, while recursing into the "
          f"smaller half only keeps {ddf['quick tail-elim (sorted)'].iloc[-1]} frames\n")
    n_eq = int(min(big, 900))
    lomuto_eq = quick_sort_depth([5.0] * n_eq)
    three_eq = quick3_sort_depth([5.0] * n_eq)
    sat_n = int(np.floor(0.99 * (sat - 5)))
    print(f"the extreme of that failure, n = {n_eq} keys that are all equal: Lomuto's stack is "
          f"{lomuto_eq} frames deep, i.e. exactly n - it peels one equal element per level, so at "
          f"n > {sat_n:,} it raises RecursionError instead of sorting; the 3-way partition sorts the "
          f"whole array in {three_eq} frame(s) (the root plus one empty call), one partition and no "
          f"descent. This is not contrived for the portal: a city where every listing rounds to the same "
          f"USD/m², or a sort by `district` with four values, is exactly this input\n")
    record("6", "recursion depth", f"n = {big:,}, {d_big:,} distinct keys",
           "Θ(log n) stack, or Θ(n) with a bad pivot or duplicate keys",
           f"merge {ddf['merge (random)'].iloc[-1]} frames, Lomuto quick sort "
           f"{ddf['quick median3 (random)'].iloc[-1]}, 3-way quick sort "
           f"{ddf['quick 3-way (random)'].iloc[-1]}, first pivot Θ(n) (RecursionError at {sat})")
    return ddf


def stage6_plot(bdf, ddf):
    """The two figures of this stage: time scaling and the comparison-count model."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for c in bdf.columns:
        ax[0].plot(bdf.index.to_numpy(dtype=float), bdf[c].to_numpy(), "o-", ms=3, label=c)
    ns = bdf.index.to_numpy(dtype=float)
    ref = bdf["merge"].dropna()
    if len(ref) > 1:
        k = ref.iloc[0] / (ref.index[0] * np.log2(ref.index[0]))
        ax[0].plot(ns, k * ns * np.log2(ns), "k--", lw=1, label="reference c·n·log₂n")
        k2 = bdf["insertion"].dropna().iloc[0] / bdf["insertion"].dropna().index[0] ** 2
        ax[0].plot(ns, k2 * ns ** 2, "k:", lw=1, label="reference c·n²")
    ax[0].set(xscale="log", yscale="log", xlabel="n", ylabel="milliseconds",
              title="Measured time: two families, two slopes")
    ax[0].legend(fontsize=9)
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["quick first (sorted, n≤900)"].to_numpy(), "^-",
               label="quick, first pivot, sorted input (n ≤ 900 - above that: RecursionError)")
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["quick median3 (random)"].to_numpy(), "s-",
               label="quick, Lomuto median-of-3, random input")
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["quick 3-way (random)"].to_numpy(), "d-",
               label="quick, 3-way partition, random input")
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["quick tail-elim (sorted)"].to_numpy(), "v--",
               label="quick, first pivot + recurse into the smaller half")
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["merge (random)"].to_numpy(), "o-", label="merge")
    ax[1].plot(ddf.index.to_numpy(dtype=float), ddf["⌈log₂n⌉ + 1"].to_numpy(), "k--", lw=1,
               label="⌈log₂n⌉ + 1")
    ax[1].axhline(1_000, color="crimson", ls=":", lw=1, label="Python recursion limit")
    ax[1].set(xscale="log", yscale="log", xlabel="n", ylabel="stack frames",
              title="Recursion depth: Θ(log n) vs the pathological Θ(n)")
    ax[1].legend(fontsize=9)
    fig.suptitle("Stage 6: Θ(n log n) is a lower bound for comparisons, not for every sort")
    fig.tight_layout()
    save_plot(fig, "stage6_sorting.png")

