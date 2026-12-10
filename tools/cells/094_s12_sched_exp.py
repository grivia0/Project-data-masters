# ==========================================================================
#  Stage 12.1 experiment - scheduling the broker's day, and packing the moving budget
# ==========================================================================
def stage12_schedule(ctx):
    """Interval scheduling (greedy is optimal) and 0/1 knapsack (DP is, greedy is not), on the real catalogue."""
    ls_df = ctx["listings"]
    rng = np.random.default_rng(SEED + 12)

    # ---- the calendar: n viewing appointments over 10 working days, shaped by the real listings ----
    n_max = int(min(cap(800, ctx["n"], floor=200), len(ls_df)))          # the largest calendar the sweep needs
    n = int(min(cap(400, ctx["n"], floor=100), len(ls_df)))
    pick = ls_df.iloc[:n_max]
    day = rng.integers(0, 10, n_max)
    start = day * 1440 + rng.integers(9 * 60, 19 * 60, n_max)            # a working day, 09:00-19:00
    dur = np.clip(15 + pick["area"].to_numpy(float) / 4.0, 20, 90).astype(int)   # a bigger flat takes longer
    intervals = [(int(s), int(s + d), float(p) / 1000.0, i)          # value in thousands: a pricey flat is worth it
                 for i, (s, d, p) in enumerate(zip(start, dur, pick["price"].to_numpy(float)))]

    fcfs = interval_greedy(intervals[:n], "arrival")
    by_start = interval_greedy(intervals[:n], "start")
    by_finish = interval_greedy(intervals[:n], "finish")
    dp, t_dp = timed(weighted_interval_dp, intervals[:n])
    _, t_greedy = timed(interval_greedy, intervals[:n], "finish")

    # ---- is the DP right? exhaustively enumerate 14 appointments and compare ----
    small = intervals[:14]
    best_brute = 0.0
    for r in range(len(small) + 1):
        for combo in itertools.combinations(small, r):
            seq = sorted(combo, key=lambda x: x[0])
            if all(seq[k][1] <= seq[k + 1][0] for k in range(len(seq) - 1)):
                best_brute = max(best_brute, sum(x[2] for x in seq))
    check = weighted_interval_dp(small)
    assert abs(check["value"] - best_brute) < 1e-9, (check["value"], best_brute)

    cal = intervals[:n]
    sched_df = pd.DataFrame([
        {"rule": "first come, first served", "appointments": len(fcfs), "value": interval_value(fcfs, cal)},
        {"rule": "greedy by earliest start", "appointments": len(by_start),
         "value": interval_value(by_start, cal)},
        {"rule": "greedy by earliest finish", "appointments": len(by_finish),
         "value": interval_value(by_finish, cal)},
        {"rule": "DP over intervals (max value)", "appointments": len(dp["chosen"]), "value": dp["value"]},
    ]).set_index("rule")
    sched_df["appointments / best"] = sched_df["appointments"] / sched_df["appointments"].max()
    sched_df["value / best"] = sched_df["value"] / sched_df["value"].max()
    table(sched_df.round(3), index=True,
          caption="Stage 12: booking the broker's day. Earliest-finish greedy takes the most appointments - the "
                  "exchange argument made concrete - but the DP takes the most *value*, and the two sets differ")

    # ---- does the picture change with the size of the calendar? ----
    rows = []
    for nn in (100, 200, 400, 800):
        inst = intervals[:nn]
        g = interval_greedy(inst, "finish")
        d, t = timed(weighted_interval_dp, inst)
        rows.append({"appointments": nn, "greedy count": len(g), "DP count": len(d["chosen"]),
                     "DP value": d["value"], "greedy value": interval_value(g, inst),
                     "DP time (ms)": t * 1e3})
    sch_scale = pd.DataFrame(rows).set_index("appointments")
    table(sch_scale.round(3), index=True,
          caption="Stage 12: the same rules on growing calendars. Greedy is Θ(n log n) and so is the DP - the "
                  "sort dominates both, so the DP costs a constant factor more for a strictly better answer")
    print(f"Stage 12.1  {n} appointments over ten days: earliest-finish greedy books "
          f"{len(by_finish)} (the maximum), first-come-first-served {len(fcfs)}, while the value DP books "
          f"{len(dp['chosen'])} worth {dp['value']:,.0f}k against greedy's {interval_value(by_finish, cal):,.0f}k - "
          f"in {fmt_s(t_dp)} against {fmt_s(t_greedy)}")
    record("12", "Greedy vs DP (interval scheduling)", f"{n} viewing appointments", "Θ(n log n) both",
           f"earliest-finish greedy books {len(by_finish)} appointments (the maximum), first-come-first-served "
           f"{len(fcfs)}; the DP maximises value instead: {dp['value']:,.0f}k in {fmt_s(t_dp)} against "
           f"{fmt_s(t_greedy)} for greedy")
    return {"sched": sched_df, "scale": sch_scale, "dp": dp, "n": n, "t_greedy": t_greedy, "t_dp": t_dp,
            "intervals": cal}


sched = stage12_schedule(ctx)
