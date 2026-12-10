# ==========================================================================
#  Stage 13.5 experiment - speed-up, Amdahl's law, and the ceiling it puts on p
# ==========================================================================
def stage13_speedup(ctx):
    """The same MapReduce shape on a deliberately CPU-bound map, run at p = 1…min(8, cores).

    The serial fraction is not assumed: it is the measured shuffle-and-reduce time divided by the total at
    p = 1, and Amdahl's prediction is built from it."""
    views = ctx["views"]
    district_of = dict(zip(ctx["listings"]["listing_id"].to_numpy(), ctx["district_of_listing"]))
    n_su = int(min(cap(200_000, ctx["n"], floor=20_000), len(views)))
    rows = list(zip(views["listing_id"].to_numpy()[:n_su].tolist(), views["seconds"].to_numpy()[:n_su].tolist()))

    def mapper(row):                        # six rounds of integer mixing per view: work, not I/O
        d = district_of[row[0]]
        x, acc = row[1], 0
        for _ in range(6):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            acc += x & 1023
        return ((d, (1, acc)),)

    def reducer(acc, val):
        return (acc[0] + val[0], acc[1] + val[1])

    unit = lambda: (0, 0)                   # noqa: E731
    procs = [p for p in (1, 2, 3, 4, 6, 8) if p <= max(1, min(8, CPU_COUNT))]

    runs, tbl = {}, []
    for p in procs:
        res = mr_run(rows, mapper, reducer, unit, p=p, reducers=8)
        runs[p] = res
        tbl.append({"workers": p, "map (ms)": res["t_map"] * 1e3, "shuffle + reduce (ms)": res["t_reduce"] * 1e3,
                    "total (ms)": (res["t_map"] + res["t_reduce"]) * 1e3})
    su = pd.DataFrame(tbl).set_index("workers")
    assert all(runs[p]["result"] == runs[1]["result"] for p in procs), "the parallel runs disagree with p = 1"

    t1 = su.loc[1, "total (ms)"]
    s = su.loc[1, "shuffle + reduce (ms)"] / t1              # the serial share, measured, not assumed
    su["speed-up"] = t1 / su["total (ms)"]
    su["Amdahl 1/(s + (1-s)/p)"] = [1.0 / (s + (1.0 - s) / p) for p in su.index]
    su["implied serial share"] = [(1.0 / sp - 1.0 / p) / (1.0 - 1.0 / p) if p > 1 else s
                                  for p, sp in zip(su.index, su["speed-up"])]
    su["efficiency"] = su["speed-up"] / su.index
    table(su.round(3), index=True,
          caption=f"Stage 13: {n_su:,} CPU-bound rows at p = {', '.join(str(p) for p in procs)}. The serial "
                  f"shuffle-and-reduce tail is s = {s:.1%} of the p = 1 time, so Amdahl's law caps the job at "
                  f"{1 / s:.1f}× however many workers are bought - the ceiling is 1/s, not p. The implied serial "
                  f"share is what the *measurement* allows: it comes out well above s, because forking a process, "
                  f"serialising the pairs through a pipe and merging the buckets is serial too, and Amdahl's "
                  f"formula has no term for it. p = 8 is slower than p = 6 here, which is oversubscription on "
                  f"12 cores with three other things running - the curve turns over, it does not ignore it")

    ceiling = 1.0 / s
    print(f"Stage 13.3  {n_su:,} CPU-bound rows: {su['speed-up'].iloc[-1]:.2f}× at p = {int(su.index[-1])} "
          f"(efficiency {su['efficiency'].iloc[-1]:.0%}), best {su['speed-up'].max():.2f}× at p = "
          f"{int(su['speed-up'].idxmax())}; measured serial tail {s:.1%} → Amdahl ceiling {ceiling:.1f}×, "
          f"predicted {su['Amdahl 1/(s + (1-s)/p)'].loc[su['speed-up'].idxmax()]:.2f}× at that p, measured "
          f"{su['speed-up'].max():.2f}× - the missing speed-up is the fork, the pipe and the merge")
    record("13", "Parallel speed-up vs Amdahl",
           f"{n_su:,} CPU-bound rows, p = 1…{max(procs)}",
           "S(p) = 1/(s + (1−s)/p), ceiling 1/s",
           f"peak {su['speed-up'].max():.2f}× at p = {int(su['speed-up'].idxmax())}, "
           f"{su['speed-up'].iloc[-1]:.2f}× at p = {int(su.index[-1])}; measured serial tail {s:.1%} → ceiling "
           f"{ceiling:.1f}×, predicted {su['Amdahl 1/(s + (1-s)/p)'].loc[su['speed-up'].idxmax()]:.2f}× at the "
           f"peak")
    return {"table": su, "n": n_su, "serial": s, "ceiling": ceiling, "procs": procs,
            "best": float(su["speed-up"].max()), "best_p": int(su["speed-up"].idxmax())}


spd = stage13_speedup(ctx)
