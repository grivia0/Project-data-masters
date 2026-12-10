# ==========================================================================
#  Stage 2.2 - the four applications: queue, stack, deque, linked list
# ==========================================================================
def stage2_apps(ctx):
    listings, views = ctx["listings"], ctx["views"]
    rng = np.random.default_rng(SEED + 2)

    # ---- 1. moderation queue: listings priced above 3× the district median ----
    med = listings.groupby("district")["price"].transform("median").to_numpy(dtype=float)
    flagged = listings.loc[listings["price"].to_numpy(dtype=float) > 3.0 * med, "listing_id"].to_numpy()
    m = cap(4000, ctx["n"], floor=300)
    flagged = flagged[:m]

    q_ll = ll_new()
    _, t_push = timed(lambda: [queue_push_linked(q_ll, int(x)) for x in flagged])
    _, t_pop_ll = timed(lambda: [queue_pop_linked(q_ll) for _ in range(len(flagged))])

    q_arr = [int(x) for x in flagged]                     # same data in a list-based queue
    _, t_pop_arr = timed(lambda: [queue_pop_array(q_arr) for _ in range(len(flagged))])

    print(f"moderation queue: {len(flagged):,} flagged listings ({len(flagged) / len(listings):.1%} of the "
          f"catalogue) - threshold = 3× the median price of the district")
    print(f"  linked-list queue: enqueue {fmt_s(t_push)}, dequeue all {fmt_s(t_pop_ll)}  (Θ(1) per operation)")
    print(f"  list-based queue : dequeue all {fmt_s(t_pop_arr)} with pop(0) - Θ(m) per dequeue, "
          f"so Θ(m²) for the whole queue (see the growth table below)")

    # growth of the total dequeue cost: Θ(m) for the linked list, Θ(m²) for list.pop(0)
    q_rows = []
    for m in [1_000, 2_000, 4_000, 8_000, 16_000]:
        q_l = ll_new(range(m))
        _, t_l = timed(lambda: [queue_pop_linked(q_l) for _ in range(m)])
        q_a = list(range(m))
        _, t_a = timed(lambda: [queue_pop_array(q_a) for _ in range(m)])
        q_rows.append({"m": m, "linked list": t_l, "list.pop(0)": t_a, "ratio": t_a / t_l})
    q_df = pd.DataFrame(q_rows).set_index("m")
    disp = pd.DataFrame({"linked list": q_df["linked list"].map(fmt_s),
                         "list.pop(0)": q_df["list.pop(0)"].map(fmt_s),
                         "ratio": q_df["ratio"].map(lambda v: f"{v:.1f}×")})
    table(disp, caption="Stage 2: dequeue m elements (total time) - the linked list is linear, "
                        "the array quadratic:")
    print("the ratio grows with m: Θ(m²) / Θ(m) = Θ(m) - the linked list wins from m ≈ 4 000 upwards, "
          "below that the C-level memmove of a short array is still cheaper than interpreted pointer "
          "chasing\n")
    record("2", "queue (FIFO)", f"dequeue of m = {q_df.index[-1]:,} elements",
           "Θ(m) linked list vs Θ(m²) list.pop(0)",
           f"{fmt_s(q_df['linked list'].iloc[-1])} vs {fmt_s(q_df['list.pop(0)'].iloc[-1])} "
           f"= {q_df['ratio'].iloc[-1]:.1f}×")

    # ---- 2. filter history as a stack: change / undo ----
    price_cap, dist_choice, hist = 300_000.0, None, []
    n_ops = cap(50_000, ctx["n"], floor=5_000)
    undo_done = 0
    for _ in range(n_ops):
        if hist and rng.random() < 0.35:                  # "undo" -> pop
            price_cap, dist_choice = stack_pop_array(hist)
            undo_done += 1
        else:                                             # "change filter" -> push the old state
            stack_push_array(hist, (price_cap, dist_choice))
            price_cap = float(np.round(rng.uniform(40_000, 500_000) / 1000) * 1000)
            dist_choice = DISTRICT_NAMES[int(rng.integers(0, len(DISTRICTS)))]
    print(f"filter stack: {n_ops:,} user actions, {undo_done:,} undos (35 % of the actions), "
          f"max depth {len(hist):,} -> stack is Θ(1) per push/pop, Θ(depth) memory")
    record("2", "stack (LIFO, filter undo)", f"{n_ops:,} filter changes with undo", "Θ(1) push/pop",
           f"{undo_done:,} undos replayed, depth {len(hist):,}")

    # ---- 3. the last 20 viewed listings per user -> deque(maxlen=20) ----
    keep = 20
    n_rows = cap(200_000, ctx["n"], floor=20_000)
    recent = {}
    t0 = time.perf_counter()
    for u, l in zip(views["user_id"].to_numpy()[:n_rows], views["listing_id"].to_numpy()[:n_rows]):
        if int(u) not in recent:
            recent[int(u)] = deque(maxlen=keep)
        recent[int(u)].append(int(l))
    t_deque = time.perf_counter() - t0
    sizes = [len(d) for d in recent.values()]
    exact = list(zip(views["user_id"].to_numpy()[:n_rows].tolist(),
                     views["listing_id"].to_numpy()[:n_rows].tolist()))
    print(f"recently viewed: {n_rows:,} view events from {len(recent):,} users kept in deques of "
          f"maxlen={keep} in {fmt_s(t_deque)}; average fill {np.mean(sizes):.1f}/{keep}, "
          f"memory {human(size_of(recent))} instead of {human(size_of(exact))} for the exact history")
    record("2", "deque(maxlen=20)", "last 20 viewed listings per user", "Θ(1) append, Θ(1) eviction",
           f"{len(recent):,} deques for {n_rows:,} views in {fmt_s(t_deque)}; "
           f"{human(size_of(recent))} vs {human(size_of(exact))} exact")

    # ---- 4. favourites as a linked list: O(n) membership vs Θ(1) hash set ----
    n_fav_users = cap(500, ctx["n"], floor=50)
    favs, fav_sets = {}, {}
    for u, l in zip(views["user_id"].to_numpy()[:n_rows], views["listing_id"].to_numpy()[:n_rows]):
        u, l = int(u), int(l)
        if u >= n_fav_users:
            continue
        if u not in fav_sets:
            favs[u], fav_sets[u] = ll_new(), set()
        if l not in fav_sets[u]:
            fav_sets[u].add(l)
            ll_push_front(favs[u], l)                     # newest favourite at the head
    steps_scan = [ll_find(favs[u], int(views["listing_id"].to_numpy()[0]))[1] for u in favs][:200]
    print(f"favourites: {n_fav_users:,} users, {sum(f['size'] for f in favs.values()):,} favourite entries; "
          f"a linear scan of a list of {np.mean([f['size'] for f in favs.values()]):.0f} nodes visits "
          f"{np.mean(steps_scan):.0f} nodes on average, a hash set answers in 1 step")
    record("2", "linked list (favourites)", "membership test in the favourites list", "O(n) scan vs Θ(1) hash set",
           f"{np.mean(steps_scan):.0f} nodes scanned on average")
    return ctx
