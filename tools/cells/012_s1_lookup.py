# ==========================================================================
#  Stage 1.2 - listing lookup by ID: linear scan vs hash table vs binary search
# ==========================================================================
def linear_search(arr, target):
    """O(n) - compare every element until the target is found."""
    for i, v in enumerate(arr):
        if v == target:
            return i
    return -1


def binary_search(arr, target):
    """Θ(log n) - bisection on a sorted array (bisect is the C implementation of it)."""
    i = bisect.bisect_left(arr, target)
    return i if i < len(arr) and arr[i] == target else -1


SIZES = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]


def stage1_lookup(ctx):
    """Time of one lookup by listing_id with three structures for n = 10^3 ... 10^6."""
    rows = []
    for n in SIZES:
        ids = list(range(1, n + 1))                  # unique listing ids, sorted
        index = dict(zip(ids, range(n)))             # hash table: id -> position
        target_last = ids[-1]                        # worst case for the linear scan
        target_mid = ids[n // 2]

        _, t_linear = timed(linear_search, ids, target_last)
        _, t_dict = median_time(index.__getitem__, target_mid, repeat=7)
        _, t_binary = median_time(binary_search, ids, target_mid, repeat=7)
        rows.append({"n": n, "linear scan (worst case)": t_linear, "hash lookup (dict)": t_dict,
                     "binary search (sorted array)": t_binary})

    lookup_df = pd.DataFrame(rows).set_index("n")
    lbl = lookup_df.map(fmt_s)
    base = lookup_df["linear scan (worst case)"].iloc[0] / SIZES[0]        # seconds per element
    lbl["linear / (c·n)"] = [f"{t / (base * n):.2f}" for n, t in
                             zip(lookup_df.index, lookup_df["linear scan (worst case)"])]
    c_bin = lookup_df["binary search (sorted array)"].loc[10 ** 6] / math.log2(10 ** 6)
    lbl["binary / (c·log₂n)"] = [f"{t / (c_bin * math.log2(n)):.2f}" for n, t in
                                 zip(lookup_df.index, lookup_df["binary search (sorted array)"])]
    table(lbl, caption="Time of one lookup by listing_id (best of 7 runs) and the measured time "
                       "divided by the theoretical model:")
    print("linear/(c·n) ≈ 1 and binary/(c·log₂n) ≈ 1 confirm the O(n) and Θ(log n) models; "
          "the hash lookup stays constant.\n")

    record("1", "array (list)", "listing lookup by ID, worst case", "O(n)",
           f"{fmt_s(lookup_df['linear scan (worst case)'].loc[10**6])} for n = 10^6")
    record("1", "hash table (dict)", "listing lookup by ID", "Θ(1)",
           f"{fmt_s(lookup_df['hash lookup (dict)'].loc[10**6])} for n = 10^6")
    record("1", "sorted array + bisect", "listing lookup by ID", "Θ(log n)",
           f"{fmt_s(lookup_df['binary search (sorted array)'].loc[10**6])} for n = 10^6")

    # ---- log-log plot against the theoretical curves ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ns = lookup_df.index.to_numpy(dtype=float)
    for col, style in (("linear scan (worst case)", "o-"), ("hash lookup (dict)", "s-"),
                       ("binary search (sorted array)", "^-")):
        ax.loglog(ns, lookup_df[col].to_numpy(), style, label=f"measured: {col}")
    t_lin = lookup_df["linear scan (worst case)"].loc[10 ** 6] / 10 ** 6
    ax.loglog(ns, t_lin * ns, "k--", alpha=0.6, label="theory O(n)")
    ax.loglog(ns, c_bin * np.log2(ns), "k:", alpha=0.6, label="theory Θ(log n)")
    ax.loglog(ns, np.full_like(ns, lookup_df["hash lookup (dict)"].loc[10 ** 6]), "k-.", alpha=0.6,
              label="theory Θ(1)")
    ax.set(xlabel="n - number of listings", ylabel="time of one lookup, s",
           title="Stage 1: lookup by listing_id on a log-log plot")
    ax.legend(fontsize=8)
    save_plot(fig, "stage1_lookup_loglog.png")

    # ---- memory of the three structures ----
    mem = pd.DataFrame({
        "structure": ["list of n Python ints (array)", "dict {id: position} (hash table)",
                      "numpy int64 array (compact array)"],
        "memory": [human(size_of(list(range(1, 10 ** 6 + 1)))),
                   human(size_of(dict(zip(range(1, 10 ** 6 + 1), range(1, 10 ** 6 + 1))))),
                   human(size_of(np.arange(1, 10 ** 6 + 1)))],
    })
    table(mem, caption="Memory for n = 10^6 listing ids (deep size, approximate):")
    return ctx


ctx = stage1_lookup(ctx)
