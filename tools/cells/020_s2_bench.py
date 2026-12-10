# ==========================================================================
#  Stage 2.3 - array vs linked list: insertion and deletion at the front/middle
# ==========================================================================
def stage2_bench(ctx):
    max_n = cap(50_000, ctx["n"], floor=5_000)
    sizes = sorted({1_000, max(1_000, max_n // 5), max_n})
    rows = []
    for n in sizes:
        k = n // 2
        arr = list(range(n))
        ll = ll_new(range(n))
        mid = ll_nth(ll, k)                              # the node at position k, found once

        _, t_arr_front = median_time(arr.insert, 0, -1, repeat=5)
        _, t_arr_mid = median_time(arr.insert, k, -1, repeat=5)
        _, t_arr_del0 = median_time(arr.pop, 0, repeat=5)
        _, t_ll_front = median_time(ll_push_front, ll, -1, repeat=5)
        _, t_ll_mid = median_time(ll_insert_after, ll, mid, -1, repeat=5)
        _, t_ll_del0 = median_time(ll_pop_front, ll, repeat=5)
        _, t_ll_find = median_time(ll_nth, ll, k, repeat=5)      # reaching position k
        rows.append({"n": n,
                     "array: insert front": t_arr_front, "linked: insert front": t_ll_front,
                     "array: insert middle": t_arr_mid, "linked: insert middle (node known)": t_ll_mid,
                     "linked: reach position k": t_ll_find,
                     "array: delete front": t_arr_del0, "linked: delete front": t_ll_del0})

    bench = pd.DataFrame(rows).set_index("n")
    table(bench.map(fmt_s), caption="Stage 2: one insertion / deletion, n elements (median of 5 runs):")
    print("array: insert(0)/insert(k) shift Θ(n) pointers with one C-level memmove;\n"
          "linked list: Θ(1) pointer rewrites once the node is known, but reaching it costs Θ(n)\n"
          "interpreted dict lookups - so the asymptotically better structure is not always faster in Python.\n")

    record("2", "array (list)", "insert at the front, n = " + f"{sizes[-1]:,}", "O(n)",
           fmt_s(bench['array: insert front'].iloc[-1]))
    record("2", "linked list (dict nodes)", "insert at the front, node known", "Θ(1)",
           fmt_s(bench['linked: insert front'].iloc[-1]))
    record("2", "linked list (dict nodes)", "insert in the middle incl. the walk to position n/2", "O(n)",
           fmt_s((bench['linked: reach position k'] + bench['linked: insert middle (node known)']).iloc[-1]))
    record("2", "array vs linked list", "memory for n = " + f"{sizes[-1]:,} elements", "Θ(n) both",
           f"{human(size_of(list(range(sizes[-1]))))} vs {human(size_of(ll_new(range(sizes[-1]))))}")

    # ---- membership test in the favourites list: O(n) scan vs Θ(1) hash set ----
    scan_rows = []
    for size in [100, 1_000, 10_000, cap(50_000, ctx["n"], floor=5_000)]:
        ll_big = ll_new(range(size))
        _, t_scan = median_time(ll_find, ll_big, size - 1, repeat=3)        # worst case: the last node
        hash_set = set(range(size))
        _, t_hash = median_time(hash_set.__contains__, size - 1, repeat=5)
        in_list = list(range(size))
        _, t_c_list = median_time(in_list.__contains__, size - 1, repeat=5)
        scan_rows.append({"n": size, "linked list scan (dict nodes)": t_scan, "list / set / dict `in`": t_c_list,
                          "hash set": t_hash, "speed-up": t_scan / t_hash})
    scan_df = pd.DataFrame(scan_rows).set_index("n")
    disp = pd.DataFrame({c: scan_df[c].map(fmt_s) for c in scan_df.columns if c != "speed-up"})
    disp["speed-up"] = scan_df["speed-up"].map(lambda v: f"{v:,.0f}×")
    table(disp, caption="Stage 2: membership test of the last favourite, n entries:")
    record("2", "linked list (favourites)", "membership test of the last of n favourites",
           "O(n) scan vs Θ(1) hash set",
           f"{fmt_s(scan_df['linked list scan (dict nodes)'].iloc[-1])} vs "
           f"{fmt_s(scan_df['hash set'].iloc[-1])} for n = {scan_df.index[-1]:,}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ns = bench.index.to_numpy(dtype=float)
    for col, style in (("array: insert front", "o-"), ("array: insert middle", "o--"),
                       ("linked: insert front", "s-"), ("linked: insert middle (node known)", "s--"),
                       ("array: delete front", "^-"), ("linked: delete front", "v-")):
        ax[0].loglog(ns, bench[col].to_numpy(), style, label=col)
    ax[0].set(xlabel="n - number of elements", ylabel="time of one operation, s",
              title="Array vs linked list (front / middle)")
    ax[0].legend(fontsize=7)

    ax[1].loglog(ns, (bench["linked: reach position k"] + bench["linked: insert middle (node known)"]).to_numpy(),
                 "s-", label="linked: middle insert incl. the walk")
    ax[1].loglog(ns, bench["array: insert middle"].to_numpy(), "o--", label="array: middle insert")
    ax[1].loglog(ns, bench["linked: insert front"].to_numpy(), "s--", label="linked: front insert (Θ(1))")
    ax[1].loglog(scan_df.index.to_numpy(dtype=float),
                 scan_df["linked list scan (dict nodes)"].to_numpy(), "d-",
                 label="linked list: membership scan (O(n))")
    ax[1].loglog(scan_df.index.to_numpy(dtype=float), scan_df["hash set"].to_numpy(), "k-.",
                 label="hash set: membership (Θ(1))")
    ax[1].set(xlabel="n", ylabel="seconds", title="The walk to the position is what costs O(n)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save_plot(fig, "stage2_array_vs_linked.png")
    return ctx


def stage2(ctx):
    """Stage 2: applications (queue, stack, deque, favourites) and the array/linked-list benchmark."""
    return stage2_bench(stage2_apps(ctx))


ctx = stage2(ctx)
