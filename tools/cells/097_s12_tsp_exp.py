# ==========================================================================
#  Stage 12.3 experiment - the broker's tour: heuristics against the exact answer
# ==========================================================================
def stage12_route(ctx):
    """A day of viewings across the city: nearest neighbour and 2-opt against Held-Karp, plus two lower bounds."""
    ls_df = ctx["listings"]
    pool = ls_df[["lat", "lon"]].to_numpy(float)                          # the whole catalogue: a tour over the city
    rng = np.random.default_rng(SEED + 123)
    order = rng.permutation(len(pool))

    # ---- first, a size where the exact answer is affordable: k = 6 ... 12 ----
    rows = []
    for k in (6, 8, 10, 12):
        xy = pool[order[:k]]
        D = route_matrix(xy)
        nn, t_nn = timed(nearest_neighbour, D, 0)
        nn_len = tour_length(D, nn)
        opt, t_opt = timed(two_opt, D, nn)
        rand_start = [int(i) for i in rng.permutation(k)]
        rnd, t_rnd = timed(two_opt, D, rand_start)
        hk, t_hk = timed(held_karp, D)
        bound, tree = mst_lower_bound(D), one_tree_bound(D)
        rows.append({"stops": k, "NN": nn_len, "NN + 2-opt": opt["length"], "2-opt from random": rnd["length"],
                     "Held-Karp (exact)": hk["length"], "MST bound": bound, "1-tree bound": tree,
                     "NN gap": nn_len / hk["length"] - 1, "2-opt gap": opt["length"] / hk["length"] - 1,
                     "random gap": rnd["length"] / hk["length"] - 1, "exact time (ms)": t_hk * 1e3})
        assert hk["length"] >= tree - 1e-9 >= bound - 1e-9, (hk["length"], tree, bound)   # both bounds hold
    exact = pd.DataFrame(rows).set_index("stops")
    table(exact.round(4), index=True,
          caption="Stage 12: the tour of k flats drawn from the whole city. Nearest neighbour is 19-38 % long; 2-opt "
                  "removes almost all of that - but at 10 stops the same 2-opt started from a random order beats the "
                  "one started from nearest neighbour, which is exactly why a heuristic carries no guarantee. "
                  "Θ(k²) against Θ(k²2ᵏ)")

    # ---- then, sizes where only the heuristics run: three starts, and the spread between them ----
    rows = []
    for k in (20, 40, 80, 160):
        kk = min(k, len(pool))
        xy = pool[order[:kk]]
        D = route_matrix(xy)
        nn, t_nn = timed(nearest_neighbour, D, 0)
        runs, t_tot = [], 0.0
        for start in [nn] + [[int(i) for i in rng.permutation(kk)] for _ in range(2)]:
            r, t_r = timed(two_opt, D, start)
            runs.append(r)
            t_tot += t_r
        best = min(runs, key=lambda r: r["length"])
        worst_run = max(runs, key=lambda r: r["length"])
        bound, tree = mst_lower_bound(D), one_tree_bound(D)
        rows.append({"stops": kk, "NN": tour_length(D, nn), "2-opt (best of 3 starts)": best["length"],
                     "2-opt (worst start)": worst_run["length"], "MST bound": bound, "1-tree bound": tree,
                     "NN over 1-tree": tour_length(D, nn) / tree - 1,
                     "2-opt over 1-tree": best["length"] / tree - 1,
                     "spread between starts": worst_run["length"] / best["length"] - 1,
                     "time (ms)": t_tot * 1e3})
    large = pd.DataFrame(rows).set_index("stops")
    table(large.round(4), index=True,
          caption="Stage 12: Held-Karp is hopeless past 15 stops (2^15·15² ≈ 7 M transitions, doubling per stop), so "
                  "the 1-tree bound becomes the yardstick - and on Euclidean points it is barely above the bare MST, "
                  "which is why it is not the whole story. The spread between three 2-opt starts measures what is "
                  "left on the table: a heuristic can only be as honest as its restarts")

    k10 = exact.loc[10]
    big = large.iloc[-1]
    print(f"Stage 12.4  ten stops across the city: nearest neighbour {k10['NN']:.2f} km "
          f"({k10['NN gap']:+.1%} off), after 2-opt {k10['NN + 2-opt']:.2f} km "
          f"({k10['2-opt gap']:+.1%} off), exact {k10['Held-Karp (exact)']:.2f} km proven in "
          f"{fmt_s(k10['exact time (ms)'] / 1e3)}; at {int(large.index[-1])} stops the best of three 2-opt starts "
          f"ends {big['2-opt over 1-tree']:+.1%} above the 1-tree bound with a {big['spread between starts']:.1%} "
          f"spread across starts, in {fmt_s(big['time (ms)'] / 1e3)}")
    record("12", "TSP (nearest neighbour / 2-opt / Held-Karp)", "one day of viewings across the city",
           "Θ(k²) heuristics vs Θ(k²2^k) exact",
           f"{int(exact.index[-1])} stops: NN {exact['NN gap'].iloc[-1]:+.1%}, 2-opt "
           f"{exact['2-opt gap'].iloc[-1]:+.1%} off the exact tour; {int(large.index[-1])} stops: best of three "
           f"2-opt starts {large['2-opt over 1-tree'].iloc[-1]:+.1%} above the 1-tree bound, "
           f"{large['spread between starts'].iloc[-1]:.1%} spread between starts")
    return {"exact": exact, "large": large}


route = stage12_route(ctx)