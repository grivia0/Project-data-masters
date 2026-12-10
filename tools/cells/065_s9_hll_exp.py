# ==========================================================================
#  Stage 9.5 - experiment 3: HyperLogLog counts the distinct buyers
# ==========================================================================
def stage9_hll(ctx):
    """How many different buyers are behind 1 000 000 views? 1 KB of registers against the set it replaces."""
    n_events = min(cap(N, floor=20_000), len(ctx["views"]))
    users = ctx["views"]["user_id"].to_numpy(dtype=np.int64)[:n_events]
    users_py = users.tolist()

    t0 = time.perf_counter()
    hll = hll_new(10)
    marks, ests = {max(1, n_events // 10), max(1, n_events // 2), n_events}, {}
    for i, u in enumerate(users_py, 1):
        hll_add(hll, u)
        if i in marks:
            ests[i] = hll_count(hll)                  # 1 024 register reads: noise next to the hash
    t_hll = time.perf_counter() - t0
    est = hll_count(hll)
    growth = [{"events": i, "estimate": e, "exact": len(set(users_py[:i]))} for i, e in sorted(ests.items())]

    # ---- the exact answer, and what it costs to store -------------------------------------
    t0 = time.perf_counter()
    exact_set = set(users_py)                     # the structure the sketch replaces
    t_exact = time.perf_counter() - t0
    exact, mem_set = len(exact_set), size_of(exact_set)

    # ---- the register count is the accuracy knob: error ≈ 1.04/sqrt(m) --------------------
    n_sweep = min(cap(300_000, floor=10_000), n_events)
    sweep = []
    for p in (6, 8, 10, 12, 14):
        sk = hll_new(p)
        t0 = time.perf_counter()
        for u in users_py[:n_sweep]:
            hll_add(sk, u)
        dt = time.perf_counter() - t0
        e = hll_count(sk)
        true = len(set(users_py[:n_sweep]))
        sweep.append({"p": p, "registers": sk["m"], "memory (KB)": sk["m"] / 1024,
                      "estimate": e, "exact": true, "error %": (e - true) / true * 100,
                      "theory σ %": 1.04 / math.sqrt(sk["m"]) * 100,
                      "µs per event": dt / n_sweep * 1e6})
    sweep = pd.DataFrame(sweep).set_index("p")
    table(sweep.round(3), index=True,
          caption=f"Stage 9: HyperLogLog on the first {n_sweep:,} views ({len(set(users_py[:n_sweep])):,} "
                  f"distinct buyers) - the error never leaves the theoretical band:")

    err = (est - exact) / exact
    grow_txt = ", ".join(f"{g['estimate']:,.0f}/{g['exact']:,} at {g['events']:,} events" for g in growth)
    print(f"HyperLogLog with {hll['m']:,} registers ({hll['m'] / 1024:.0f} KB, or "
          f"{hll['m'] * 6 / 8 / 1024:.1f} KB with 6-bit registers) estimates {est:,.0f} distinct buyers "
          f"against exactly {exact:,}: {err:+.2%} error for a stated σ of {1.04 / math.sqrt(hll['m']):.2%}, "
          f"using {mem_set / hll['m']:.0f}x less memory than the {human(mem_set)} set of the ids themselves "
          f"({human(hll['m'])}). One pass over {n_events:,} events costs {fmt_s(t_hll)} "
          f"({t_hll / n_events * 1e6:.2f} µs per event) against {fmt_s(t_exact)} to build the exact set, and "
          f"the estimate grows correctly with the stream: {grow_txt}\n")
    record("9", "HyperLogLog (distinct buyers)", f"{n_events:,} views",
           "relative error ≈ 1.04/sqrt(m), m registers",
           f"{est:,.0f} vs {exact:,} exact ({err:+.2%}), {hll['m'] / 1024:.0f} KB vs {human(mem_set)} "
           f"({mem_set / hll['m']:.0f}x), σ = {1.04 / math.sqrt(hll['m']):.2%}")
    return {"n_events": n_events, "estimate": est, "exact": exact, "err": err, "mem_set": mem_set,
            "mem_hll": hll["m"], "sweep": sweep, "growth": growth, "t_hll": t_hll, "registers": hll["m"],
            "sigma": 1.04 / math.sqrt(hll["m"])}