# ==========================================================================
#  Stage 12.2 experiment - the moving-in budget: DP, greedy, and the granularity trade
# ==========================================================================
def stage12_knapsack(ctx):
    """Θ(n·W) against Θ(n log n): the exact answer, the greedy answer, and the coarsening that makes W affordable."""
    ls_df = ctx["listings"]
    rng = np.random.default_rng(SEED + 121)

    m = int(min(cap(60, ctx["n"], floor=20), len(ls_df)))
    weight = np.round(np.exp(rng.normal(2.0, 0.6, m)), 1) * 10                # kilos
    price = np.maximum(np.round(ls_df["price"].to_numpy(float)[:m] / 400.0), 20)   # a fraction of the flat's price
    utility = np.round(price * np.exp(rng.normal(0, 1.0, m)), 1)             # useful, but not proportionally
    items = [(float(w), float(u)) for w, u in zip(weight, utility)]
    capacity = float(int(np.sum(weight) * 0.25))          # the van holds a quarter of everything: choices bind

    dp_kn, t_dp = timed(knapsack_dp, items, capacity)
    greedy_kn = knapsack_greedy(items, capacity)
    frac = knapsack_frac_bound(items, capacity)
    k_gap = max(0.0, 1 - greedy_kn["value"] / dp_kn["value"])     # float noise can make an exact tie a hair negative
    assert dp_kn["value"] >= greedy_kn["value"] - 1e-6, (dp_kn["value"], greedy_kn["value"])

    # ---- the DP is checked against exhaustive enumeration before it is believed ----
    tiny_cap = float(int(np.sum(weight[:12]) * 0.45))
    brute = knapsack_brute(items[:12], tiny_cap)
    dp_tiny = knapsack_dp(items[:12], tiny_cap)["value"]
    assert abs(brute - dp_tiny) < 1e-6, (brute, dp_tiny)

    # ---- with many small pieces the ratio rule is almost exact; a small instance shows the worst case ----
    rng2 = np.random.default_rng(SEED + 122)
    worst = None
    for _trial in range(300):
        mm = 9
        w_s = np.round(np.exp(rng2.normal(2.0, 0.75, mm)), 1) * 10
        v_s = np.round(np.exp(rng2.normal(3.0, 0.9, mm)), 1)
        cand = [(float(a), float(b)) for a, b in zip(w_s, v_s)]
        c_s = float(int(np.sum(w_s) * 0.35))
        d_s = knapsack_dp(cand, c_s)
        g_s = knapsack_greedy(cand, c_s)
        f_s = knapsack_frac_bound(cand, c_s)
        if d_s["value"] > 0:
            gap_s = 1 - g_s["value"] / d_s["value"]
            if worst is None or gap_s > worst["gap"]:
                worst = {"gap": gap_s, "items": cand, "capacity": c_s, "dp": d_s, "greedy": g_s, "frac": f_s}
    assert knapsack_brute(worst["items"], worst["capacity"]) == worst["dp"]["value"]   # 2^9 subsets: the DP is right

    kdf = pd.DataFrame([
        {"method": "greedy by utility per ruble", "value": greedy_kn["value"], "weight": greedy_kn["weight"],
         "pieces": len(greedy_kn["chosen"])},
        {"method": "0/1 DP (exact)", "value": dp_kn["value"], "weight": dp_kn["weight"],
         "pieces": len(dp_kn["chosen"])},
        {"method": "fractional bound (LP relaxation)", "value": frac, "weight": capacity, "pieces": float("nan")},
    ]).set_index("method")
    table(kdf.round(2), index=True,
          caption=f"Stage 12: packing the moving-in budget (capacity {capacity:,.0f}, {m} pieces). Greedy ends "
                  f"{k_gap:.1%} below the exact answer and the fractional bound "
                  f"sits {frac / dp_kn['value'] - 1:.1%} above it - the two ends of the integrality gap. With sixty "
                  f"small pieces that gap is nearly closed: greedy is not wrong here, it is simply unproven")

    trap = pd.DataFrame([
        {"method": "greedy by utility per ruble", "value": worst["greedy"]["value"],
         "weight": worst["greedy"]["weight"], "pieces": len(worst["greedy"]["chosen"])},
        {"method": "0/1 DP (exact)", "value": worst["dp"]["value"], "weight": worst["dp"]["weight"],
         "pieces": len(worst["dp"]["chosen"])},
        {"method": "fractional bound (LP relaxation)", "value": worst["frac"], "weight": worst["capacity"],
         "pieces": float("nan")},
    ]).set_index("method")
    table(trap.round(2), index=True,
          caption=f"Stage 12: the same three methods on a 9-piece van (capacity {worst['capacity']:,.0f}), the worst "
                  f"of 300 searched instances for the ratio rule: greedy is {worst['gap']:.1%} below the exact "
                  f"answer and lands inside the same bracket. Few choices, big pieces, and the rule that was "
                  f"{k_gap:.1%} short on sixty pieces is now visibly wrong - the "
                  f"guarantee is what differs, not the code")

    # ---- granularity: coarsening the weights is how a pseudo-polynomial DP is made to fit ----
    rows = []
    for gfac in (1, 2, 5, 10, 20):
        coarse = [(float(int(np.ceil(w / gfac)) * gfac), u) for w, u in items]
        d = knapsack_dp(coarse, capacity)
        rows.append({"granularity": gfac, "table cells": int(len(items) * (capacity / gfac)),
                     "value": d["value"], "loss vs exact": 1 - d["value"] / dp_kn["value"]})
    gran = pd.DataFrame(rows).set_index("granularity")
    table(gran.round(4), index=True,
          caption="Stage 12: rounding the weights up to a coarser grid shrinks the Θ(n·W) table proportionally and "
                  "costs a little value. The loss is monotone, and small - which is why practical solvers do it")

    # ---- time against the capacity: the pseudo-polynomial curve, measured ----
    rows = []
    for mult in (0.25, 0.5, 0.75, 1.0):
        cap_m = float(int(np.sum(weight) * mult))
        _, t = timed(knapsack_dp, items, cap_m)
        rows.append({"capacity": cap_m, "table cells": int(len(items) * cap_m), "DP time (ms)": t * 1e3})
    kscale = pd.DataFrame(rows).set_index("capacity")
    table(kscale.round(3), index=True, caption="Stage 12: the same 60 pieces, four capacities. Doubling the budget "
                                               "doubles the table and the time - that is what pseudo-polynomial "
                                               "means, and why the granularity row above exists")

    tail = f", i.e. {k_gap:.1%} less." if k_gap > 5e-4 else ", the same packing for the same total."
    print(f"Stage 12.2  {m} pieces, capacity {capacity:,.0f}: the exact DP takes {len(dp_kn['chosen'])} pieces for "
          f"{dp_kn['value']:,.0f} of utility in {fmt_s(t_dp)} ({int(len(items) * capacity):,} table cells); "
          f"greedy takes {len(greedy_kn['chosen'])} for {greedy_kn['value']:,.0f}{tail} On the worst of 300 small "
          f"vans the same rule loses {worst['gap']:.0%}")
    record("12", "0/1 knapsack (DP, Θ(n·W))", f"moving budget {capacity:,.0f}, {len(items)} pieces",
           "Θ(n·W) vs Θ(n log n) greedy",
           f"DP {dp_kn['value']:,.0f} in {fmt_s(t_dp)}; greedy {greedy_kn['value']:,.0f} ({k_gap:.1%} short on "
           f"this van, {worst['gap']:.0%} on the worst of 300 small ones); fractional bound {frac:,.0f}")
    return {"dp": dp_kn, "greedy": greedy_kn, "frac": frac, "gran": gran, "scale": kscale, "t_dp": t_dp,
            "capacity": capacity, "items": items, "table": kdf, "trap": trap, "worst": worst, "gap": k_gap}


knap = stage12_knapsack(ctx)