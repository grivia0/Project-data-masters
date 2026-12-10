# ==========================================================================
#  Stage 1.4 - skip list: listings sorted by date (probabilistic analysis)
# ==========================================================================
def stage1_skiplist(ctx):
    """Average search steps vs 2·log₂n + 1, then the skip list of listings by date."""
    max_n = cap(100_000, ctx["n"], floor=5_000)
    sk_sizes = sorted({10 ** 3, 10 ** 4, max_n}) if max_n > 10 ** 3 else [10 ** 3]
    rng = np.random.default_rng(SEED + 11)
    steps_rows = []
    for n in sk_sizes:
        keys = rng.integers(1, 10 ** 9, size=n)            # n random keys
        sl = skip_new(SEED)
        for k in keys:
            skip_insert(sl, int(k), int(k))
        present = [int(k) for k in keys[:200]]
        missing = [int(k) for k in rng.integers(1, 10 ** 9, size=200)]
        s_hit, _ = zip(*[skip_search(sl, k)[::-1] for k in present])
        s_miss, _ = zip(*[skip_search(sl, k)[::-1] for k in missing])
        steps_rows.append({"n": n, "levels": sl["level"], "avg comparisons (found)": float(np.mean(s_hit)),
                           "avg comparisons (not found)": float(np.mean(s_miss)), "log₂n": math.log2(n),
                           "2·log₂n + 1": 2 * math.log2(n) + 1})
    steps_df = pd.DataFrame(steps_rows).set_index("n")
    table(steps_df.round(2), caption="Skip list: average number of key comparisons for one search:")
    record("1", "skip list", "key comparisons for one search", "≈ 2·log₂n + 1 (p = 1/2)",
           f"{steps_df['avg comparisons (found)'].iloc[-1]:.1f} comparisons measured for n = "
           f"{steps_df.index[-1]:,} (2·log₂n + 1 = {steps_df['2·log₂n + 1'].iloc[-1]:.1f})")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.semilogx(steps_df.index, steps_df["avg comparisons (found)"], "o-", label="measured, key found")
    ax.semilogx(steps_df.index, steps_df["avg comparisons (not found)"], "s-", label="measured, key missing")
    ax.semilogx(steps_df.index, steps_df["2·log₂n + 1"], "k--", label="theory 2·log₂n + 1")
    ax.semilogx(steps_df.index, steps_df["log₂n"], "k:", label="log₂n")
    ax.set(xlabel="n - number of nodes", ylabel="key comparisons per search",
           title="Stage 1: skip list search cost (probabilistic analysis, p = 0.5)")
    ax.legend(fontsize=8)
    save_plot(fig, "stage1_skiplist_steps.png")

    # ---- application: listings sorted by their listing date ----
    t0 = time.perf_counter()
    date_skip = skip_new(SEED)
    for lid, when in zip(listings["listing_id"], listings["listed_at"]):
        skip_insert(date_skip, when, int(lid))
    t_build = time.perf_counter() - t0

    dates = sorted(listings["listed_at"])
    mid_date = dates[len(dates) // 2]
    found_val, found_steps = skip_search(date_skip, mid_date)
    lo_date = dates[int(len(dates) * 0.95)]                # the newest 5 % of the listings
    rows_skip, t_range_skip = timed(skip_range, date_skip, lo_date, "9999")
    rows_scan, t_range_scan = timed(
        lambda: [(w, l) for w, l in zip(listings["listed_at"], listings["listing_id"])
                 if lo_date <= w <= "9999"])

    print(f"skip list of {date_skip['size']:,} listings built in {fmt_s(t_build)} using "
          f"{date_skip['level']} levels, memory {human(size_of(date_skip))}")
    print(f"search {mid_date!r} -> listing_id {found_val} in {found_steps} steps")
    print(f"range 'listings listed since {lo_date}': {len(rows_skip):,} rows in {fmt_s(t_range_skip)} "
          f"with the skip list vs {fmt_s(t_range_scan)} with a full scan "
          f"({t_range_scan / max(t_range_skip, 1e-9):.1f}× faster, both return {len(rows_scan):,} rows)")
    record("1", "skip list (listings by date)", "range query 'listed since a date'", "Θ(log n + k)",
           f"{fmt_s(t_range_skip)} vs {fmt_s(t_range_scan)} full scan")
    return ctx


ctx = stage1_skiplist(ctx)
