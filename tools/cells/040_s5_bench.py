# ==========================================================================
#  Stage 5.1 - benchmark: per-operation cost, Floyd's build, top-k vs full sort
# ==========================================================================
def stage5_bench(ctx):
    rng = np.random.default_rng(5)
    sizes = sorted({1_000, 10_000, 100_000, cap(300_000, ctx["n"], floor=20_000)})
    rows = []
    for n in sizes:
        data = rng.integers(0, 10 ** 9, size=n).tolist()

        def build_by_push(d=data):
            h = []
            for x in d:
                heap_push(h, x)
            return h

        def pop_all(h0, pop=heap_pop):
            h = list(h0)
            for _ in range(len(h)):
                pop(h)

        def heapq_build(d=data):
            h = list(d)
            heapq.heapify(h)
            return h

        h_push, t_bpush = median_time(build_by_push, repeat=3)
        _, t_floyd = median_time(heap_build, data, repeat=3)
        h_hq, t_hqbuild = median_time(heapq_build, repeat=3)
        _, t_pop = median_time(pop_all, h_push, repeat=3)
        _, t_hqpop = median_time(pop_all, h_hq, heapq.heappop, repeat=3)
        _, t_sort = median_time(sorted, data, repeat=3)
        rows.append({"n": n, "push (µs/op)": t_bpush / n * 1e6,
                     "pop (µs/op)": t_pop / n * 1e6,
                     "build: n×push (ms)": t_bpush * 1e3, "build: Floyd (ms)": t_floyd * 1e3,
                     "build: heapq (ms)": t_hqbuild * 1e3, "heapsort (ms)": (t_floyd + t_pop) * 1e3,
                     "sorted() (ms)": t_sort * 1e3, "heapq pop (µs/op)": t_hqpop / n * 1e6})
    bench = pd.DataFrame(rows).set_index("n")
    disp = bench.copy()
    for c in disp.columns:
        disp[c] = disp[c].map(lambda v: f"{v:,.2f}")
    table(disp, caption="Stage 5: binary heap, one operation and whole builds (median of 3 runs):")
    record("5", "binary heap", "push / pop, n = " + f"{bench.index[-1]:,}",
           "Θ(log n) per operation",
           f"{bench['push (µs/op)'].iloc[-1]:.2f} µs push, {bench['pop (µs/op)'].iloc[-1]:.2f} µs pop "
           f"(heapq: {bench['heapq pop (µs/op)'].iloc[-1]:.2f} µs)")
    record("5", "binary heap, Floyd's build", "n × push vs a single bottom-up build",
           "Θ(n log n) vs Θ(n)",
           f"{bench['build: n×push (ms)'].iloc[-1]:,.1f} ms vs {bench['build: Floyd (ms)'].iloc[-1]:,.1f} ms "
           f"= {bench['build: n×push (ms)'].iloc[-1] / bench['build: Floyd (ms)'].iloc[-1]:.1f}×")

    # ---- top-k: the heap keeps k keys, the sort materialises all n ----
    n_big = sizes[-1]
    big = rng.integers(0, 10 ** 9, size=n_big).tolist()
    k_rows = []
    for k in (1, 10, 100, 1_000):
        if k > n_big:
            continue
        _, t_h = median_time(lambda: topk_stream(big, k), repeat=3)
        _, t_s = median_time(lambda: sorted(big, reverse=True)[:k], repeat=3)
        _, t_hq = median_time(lambda: heapq.nlargest(k, big), repeat=3)
        k_rows.append({"k": k, "heap of size k (ms)": t_h * 1e3, "sorted()[:k] (ms)": t_s * 1e3,
                       "heapq.nlargest (ms)": t_hq * 1e3,
                       "memory Θ(k) / Θ(n)": f"{k} / {n_big:,}"})
    kdf = pd.DataFrame(k_rows).set_index("k")
    kdisp = kdf.copy()
    for c in kdisp.columns[:-1]:
        kdisp[c] = kdisp[c].map(lambda v: f"{v:,.2f}")
    table(kdisp, caption=f"Stage 5: top-k of n = {n_big:,} keys:")
    print(f"top-1 000 of {n_big:,} keys: our heap {kdf['heap of size k (ms)'].iloc[-1]:,.1f} ms, "
          f"sorted() {kdf['sorted()[:k] (ms)'].iloc[-1]:,.1f} ms, heapq.nlargest "
          f"{kdf['heapq.nlargest (ms)'].iloc[-1]:,.1f} ms - the heap wins as k grows, and it needs "
          f"k = 1 000 keys of memory instead of all {n_big:,}\n")
    print(f"heapsort {bench['heapsort (ms)'].iloc[-1]:,.1f} ms vs sorted() "
          f"{bench['sorted() (ms)'].iloc[-1]:,.1f} ms for n = {sizes[-1]:,}: the same Θ(n log n), but "
          f"sorted() is Timsort in C and heapsort here is interpreted Python - a heap's advantage is "
          f"Θ(1) extra memory and a guaranteed worst case, not speed in Python\n")
    record("5", "binary heap (top-k)", f"k = 1 000 of n = {n_big:,}",
           "Θ(n log k) vs Θ(n log n)",
           f"{kdf['heap of size k (ms)'].iloc[-1]:,.1f} ms vs {kdf['sorted()[:k] (ms)'].iloc[-1]:,.1f} ms")
    # ---- plots: log-log growth and the build comparison ----
    ns = bench.index.to_numpy(dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].loglog(ns, bench["build: n×push (ms)"].to_numpy(), "o-", label="build by n × push, measured")
    ax[0].loglog(ns, bench["build: Floyd (ms)"].to_numpy(), "s-", label="Floyd's build, measured")
    ax[0].loglog(ns, bench["build: heapq (ms)"].to_numpy(), "^-", label="heapq.heapify (C), measured")
    ref = bench["build: Floyd (ms)"].iloc[0] * (ns * np.log2(ns)) / (ns[0] * np.log2(ns[0]))
    ax[0].loglog(ns, ref, "k--", lw=1, label="reference c·n·log₂n")
    ref2 = bench["build: Floyd (ms)"].iloc[0] * ns / ns[0]
    ax[0].loglog(ns, ref2, "k:", lw=1, label="reference c·n")
    ax[0].set(xlabel="n", ylabel="milliseconds", title="Two ways to build a heap of n keys")
    ax[0].legend(fontsize=8)

    ax[1].loglog(kdf.index.to_numpy(dtype=float), kdf["heap of size k (ms)"].to_numpy(), "o-",
                 label="heap of size k (Θ(n log k))")
    ax[1].loglog(kdf.index.to_numpy(dtype=float), kdf["sorted()[:k] (ms)"].to_numpy(), "s--",
                 label="full sort, then take k (Θ(n log n))")
    ax[1].loglog(kdf.index.to_numpy(dtype=float), kdf["heapq.nlargest (ms)"].to_numpy(), "^:",
                 label="heapq.nlargest (C)")
    ax[1].set(xlabel="k", ylabel="milliseconds", title=f"Top-k of n = {sizes[-1]:,} keys")
    ax[1].legend(fontsize=8)
    fig.suptitle("Stage 5: a heap is a log-time priority queue and a linear-time build")
    fig.tight_layout()
    save_plot(fig, "stage5_heap.png")

    slope = np.polyfit(np.log(ns), np.log(bench["push (µs/op)"].to_numpy()), 1)[0]
    print(f"the measured per-operation cost grows like n^{slope:.2f} - the log factor is hidden behind "
          f"the constant for these sizes: {bench['push (µs/op)'].iloc[0]:.2f} µs at n = {sizes[0]:,} "
          f"and {bench['push (µs/op)'].iloc[-1]:.2f} µs at n = {sizes[-1]:,} "
          f"({np.log2(sizes[-1] / sizes[0]):.1f} levels more)\n")
    return bench, kdf