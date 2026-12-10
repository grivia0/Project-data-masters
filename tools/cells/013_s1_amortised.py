# ==========================================================================
#  Stage 1.3 - amortised cost of a dynamic array (list.append)
# ==========================================================================
def stage1_amortised(ctx):
    """Worst case vs amortised cost of list.append, and the O(n²) of insert(0, x)."""
    block, n_blocks = 100, cap(2000, ctx["n"], floor=600)     # 200 000 appends at full size
    appended, blocks = [], []
    for _ in range(n_blocks):
        t0 = time.perf_counter()
        for i in range(block):
            appended.append(i)
        blocks.append(time.perf_counter() - t0)
    blocks = np.array(blocks)
    median_block, worst_block = float(np.median(blocks)), float(blocks.max())

    print(f"{n_blocks * block:,} appends in blocks of {block} elements")
    print(f"median block: {fmt_s(median_block)} -> {fmt_s(median_block / block)} per append (the normal case)")
    print(f"worst block:  {fmt_s(worst_block)} -> {fmt_s(worst_block / block)} per append "
          f"= {worst_block / median_block:.1f}× the median (this block contains a reallocation that "
          f"copies the whole buffer)")
    print(f"amortised cost over the whole run: {fmt_s(blocks.sum() / (n_blocks * block))} per append")

    # total cost of n appends grows linearly -> Θ(1) amortised
    sizes = [10 ** k for k in range(3, 6)]
    totals = []
    for n in sizes:
        lst, t0 = list(range(1)), time.perf_counter()
        for i in range(n):
            lst.append(i)
        totals.append(time.perf_counter() - t0)

    # the opposite case: inserting at the FRONT shifts n elements -> Θ(n) per insert, Θ(n²) in total
    front_sizes = [10 ** k for k in range(3, 5)]
    front = []
    for n in front_sizes:
        lst, t0 = [], time.perf_counter()
        for i in range(n):
            lst.insert(0, i)
        front.append(time.perf_counter() - t0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(np.arange(len(blocks)) * block, blocks * 1e6, lw=0.8, color="#3b6ea5")
    ax[0].axhline(median_block * 1e6, color="k", ls="--", lw=1, label="median block")
    ax[0].set(title=f"Time of blocks of {block:,} appends (spikes = reallocation)",
              xlabel="elements already in the list", ylabel="block time, µs")
    ax[0].legend(fontsize=8)

    ax[1].loglog(sizes, totals, "o-", label="n appends (total)")
    ax[1].loglog(front_sizes, front, "s-", label="n inserts at the front (total)")
    ax[1].loglog(np.array(sizes, dtype=float), totals[-1] * np.array(sizes) / sizes[-1], "k--",
                 alpha=0.6, label="theory Θ(n)")
    ax[1].loglog(np.array(front_sizes, dtype=float),
                 front[-1] * (np.array(front_sizes) / front_sizes[-1]) ** 2, "k:", alpha=0.6,
                 label="theory Θ(n²)")
    ax[1].set(title="Total cost of n operations", xlabel="n", ylabel="seconds")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    save_plot(fig, "stage1_amortised.png")

    record("1", "dynamic array (list.append)", "cost of one append", "Θ(1) amortised, O(n) worst case",
           f"{fmt_s(blocks.sum() / (n_blocks * block))} amortised; worst block "
           f"{worst_block / median_block:.1f}× the median")
    record("1", "array insert at the front", "cost of one insert", "O(n) per insert, O(n²) in total",
           f"{fmt_s(front[-1] / front_sizes[-1])} per insert for n = {front_sizes[-1]:,}")
    return dict(ctx, amortised_appends=n_blocks * block)


ctx = stage1_amortised(ctx)
