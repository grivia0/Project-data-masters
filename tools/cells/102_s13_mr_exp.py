# ==========================================================================
#  Stage 13.2 experiment - one aggregation, four ways to run it
# ==========================================================================
def stage13_mapreduce(ctx):
    """Views per district and mean dwell per district: mini MapReduce at p = 1, 2, 4, against a plain loop
    and against pandas - so the price of the framework is a number, not an opinion."""
    views = ctx["views"]
    district_of = dict(zip(ctx["listings"]["listing_id"].to_numpy(), ctx["district_of_listing"]))
    n_mr = int(min(cap(400_000, ctx["n"], floor=20_000), len(views)))
    lid_arr = views["listing_id"].to_numpy()[:n_mr]
    sec_arr = views["seconds"].to_numpy()[:n_mr]
    rows = list(zip(lid_arr.tolist(), sec_arr.tolist()))

    def mapper(row):                        # one pair per view: district -> (1, seconds, longest view)
        d = district_of[row[0]]
        return ((d, (1, row[1], row[1])),)

    def reducer(acc, val):
        return (acc[0] + val[0], acc[1] + val[1], acc[2] if acc[2] >= val[2] else val[2])

    unit = lambda: (0, 0, 0)                # noqa: E731  the neutral element of the reducer

    # ---- the reference: one process, one dictionary, no framework at all ----
    t0 = time.perf_counter()
    ref = {}
    for lid, sec in rows:
        d = district_of[lid]
        c, s, m = ref.get(d, (0, 0, 0))
        ref[d] = (c + 1, s + sec, m if m >= sec else sec)
    t_loop = time.perf_counter() - t0

    # ---- what a dataframe engine does with the same rows in one core ----
    t0 = time.perf_counter()
    frame = pd.DataFrame({"district": np.array([district_of[r[0]] for r in rows], dtype=object),
                          "seconds": sec_arr})
    grp = frame.groupby("district")["seconds"].agg(["count", "sum", "max"])
    t_frame = time.perf_counter() - t0
    for d, (cnt, tot, mx) in ref.items():               # a second, independent check of the same numbers
        assert cnt == int(grp.loc[d, "count"]) and tot == int(grp.loc[d, "sum"]) and mx == int(grp.loc[d, "max"])

    runs = {}
    for p in sorted({1, 2, min(4, CPU_COUNT)}):
        res = mr_run(rows, mapper, reducer, unit, p=p, reducers=8)
        assert res["result"] == ref, f"MapReduce at p={p} disagrees with the plain loop"
        runs[p] = res

    # ---- what each configuration cost ----
    p1 = runs[1]["t_map"] + runs[1]["t_reduce"]
    rows_tbl = []
    for p, res in runs.items():
        total = res["t_map"] + res["t_reduce"]
        rows_tbl.append({"workers": p, "map + transfer (ms)": res["t_map"] * 1e3,
                         "shuffle + reduce (ms)": res["t_reduce"] * 1e3, "total (ms)": total * 1e3,
                         "speed-up": p1 / total, "buckets (reducers)": len(res["bucket sizes"]),
                         "pairs": res["pairs"]})
    mdf = pd.DataFrame(rows_tbl).set_index("workers")
    table(mdf.round(3), index=True,
          caption=f"Stage 13: the same group-by at p = {', '.join(str(p) for p in runs)} processes over "
                  f"{n_mr:,} view rows. The map phase (which is the parallel one) is also the phase that pays "
                  f"for the fork and for the pipe; the shuffle-and-reduce tail is serial, so the speed-up is "
                  f"already bending away from p - Amdahl's law, measured")

    # ---- the framework against two baselines that do the same work without it ----
    base = pd.DataFrame([
        {"engine": "plain Python loop (1 process)", "time (ms)": t_loop * 1e3},
        {"engine": "pandas groupby (1 core)", "time (ms)": t_frame * 1e3},
        {"engine": f"mini MapReduce, p = {max(runs)}", "time (ms)": (runs[max(runs)]["t_map"]
                                                                   + runs[max(runs)]["t_reduce"]) * 1e3},
    ]).set_index("engine")
    base["time / fastest"] = base["time (ms)"] / base["time (ms)"].min()
    table(base.round(3), index=True,
          caption=f"Stage 13: {n_mr:,} rows is small. A single process with a dictionary, or pandas, is "
                  f"faster than the framework - the framework is not there to be fast on one machine, it is "
                  f"there to be the same code when the rows no longer fit on one. That is the honest reading "
                  f"of this table, and it is why the next cells measure partitioning and joins instead")

    best = max(runs)
    print(f"Stage 13.1  {n_mr:,} views aggregated by {(best)} processes in "
          f"{(runs[best]['t_map'] + runs[best]['t_reduce']) * 1e3:,.1f} ms against "
          f"{p1 * 1e3:,.1f} ms for one ({p1 / (runs[best]['t_map'] + runs[best]['t_reduce']):.2f}×), "
          f"{len(runs[1]['result'])} districts, {runs[1]['pairs']:,} intermediate pairs; a plain loop needs "
          f"{t_loop * 1e3:,.1f} ms and pandas {t_frame * 1e3:,.1f} ms - the framework buys scale, not speed")
    record("13", "MapReduce (split → map → shuffle → reduce)", f"views per district, {n_mr:,} rows",
           "Θ(N/p) map, Θ(N log N) shuffle, serial reduce",
           f"p = {best}: {(runs[best]['t_map'] + runs[best]['t_reduce']) * 1e3:,.1f} ms against "
           f"{p1 * 1e3:,.1f} ms at p = 1 ({p1 / (runs[best]['t_map'] + runs[best]['t_reduce']):.2f}×); a plain "
           f"loop does it in {t_loop * 1e3:,.1f} ms - below a few hundred thousand rows the fork and the pipe "
           f"cost more than the split saves")
    return {"runs": runs, "table": mdf, "baseline": base, "n": n_mr, "loop": t_loop, "frame": t_frame,
            "result": ref, "reducers": 8, "workers": best}


mr = stage13_mapreduce(ctx)
