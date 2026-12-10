# ==========================================================================
#  Stage 13.6 - the figure: what the parallel machinery actually bought
# ==========================================================================
def stage13_plot(mr_, part_, joi_, spd_):
    """Speed-up against Amdahl, partition balance, the three joins, and the reducer stragglers."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))

    # ---- (0,0) speed-up: measured, predicted, and the ceiling ----
    su = spd_["table"]
    grid = np.arange(1, max(su.index) + 1)
    s = spd_["serial"]
    ax[0, 0].plot(grid, grid, "--", color="0.7", label="perfect scaling (S = p)")
    ax[0, 0].plot(grid, [1.0 / (s + (1.0 - s) / p) for p in grid], "-", color="tab:blue",
                  label=f"Amdahl, s = {s:.1%} (measured)")
    ax[0, 0].plot(su.index, su["speed-up"], "o", ms=7, color="tab:green", label="measured")
    ax[0, 0].axhline(spd_["ceiling"], color="tab:red", ls=":", lw=1.2, label=f"ceiling 1/s = {spd_['ceiling']:.1f}×")
    ax[0, 0].set_xlabel("worker processes p")
    ax[0, 0].set_ylabel("speed-up S(p)")
    ax[0, 0].set_title(f"Speed-up on {spd_['n']:,} CPU-bound rows\nthe serial tail, not the core count, sets the ceiling")
    ax[0, 0].legend(fontsize=8)

    # ---- (0,1) partition balance: three ways to cut the same data ----
    labels = ["hash on district\n(view log)", "hash on district\n+ salt 0-3", "range on price\n(listings)"]
    load = [max(part_["bucket_sizes"]) / part_["plain"]["mean bucket"],
            max(part_["salted_sizes"]) / part_["salted"]["mean bucket"],
            part_["table"].loc["range on price", "skew (max/mean)"]]
    bars = ax[0, 1].bar(labels, load, color=["tab:red", "tab:green", "tab:blue"], width=0.55)
    for b, v in zip(bars, load):
        ax[0, 1].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}×", ha="center", va="bottom", fontsize=9)
    ax[0, 1].axhline(1.0, color="k", lw=1, ls="--")
    ax[0, 1].set_ylabel("largest partition / average partition")
    ax[0, 1].set_title(f"{part_['parts']} partitions of the same tables\nthe hot district does "
                       f"{load[0]:.1f}× the average work, salting brings it to {load[1]:.2f}×")
    ax[0, 1].set_ylim(0, max(load) * 1.25)

    # ---- (1,0) the three joins ----
    j = joi_["table"]
    jb = ax[1, 0].bar(range(len(j)), j["time (ms)"], color=["tab:blue", "tab:gray", "tab:green"], width=0.55)
    for b, (name, row) in zip(jb, j.iterrows()):
        ax[1, 0].text(b.get_x() + b.get_width() / 2, row["time (ms)"], f"{row['time (ms)']:,.0f} ms",
                      ha="center", va="bottom", fontsize=9)
    ax[1, 0].set_xticks(range(len(j)))
    ax[1, 0].set_xticklabels([t.replace(" (", "\n(") for t in j.index], fontsize=8)
    ax[1, 0].set_ylabel("wall time, ms")
    ax[1, 0].set_title(f"{joi_['n']:,} views ⋈ {joi_['n_small']:,} listings → {joi_['rows']:,} rows\n"
                       f"build side {human(joi_['mem'])}: the join that has to hold it wins here")

    # ---- (1,1) the straggler: reducer load in the p-worker run ----
    sizes = mr_["runs"][max(mr_["runs"])]["bucket sizes"]
    ax[1, 1].bar(range(1, len(sizes) + 1), sizes, color="tab:purple", width=0.6)
    ax[1, 1].axhline(np.mean(sizes), color="k", ls="--", lw=1,
                     label=f"mean bucket {np.mean(sizes):,.0f} rows")
    ax[1, 1].set_xlabel("reducer bucket (8 buckets per worker)")
    ax[1, 1].set_ylabel("intermediate pairs")
    ax[1, 1].set_title(f"Shuffle load per bucket, {mr_['n']:,} rows, "
                       f"{len(sizes) // mr_['reducers']} workers ({mr_['reducers']} reducers each)\n"
                       f"a job waits for its fullest bucket, not its average one")
    ax[1, 1].legend(fontsize=8)

    fig.suptitle("Stage 13 — splitting the work: MapReduce, partitioning, joins, and Amdahl", fontsize=13)
    fig.tight_layout()
    save_plot(fig, "stage13_parallel.png")


def stage13(ctx, mr_=None, part_=None, joi_=None, spd_=None):
    """Stage 13: the same pipeline across processes - and the price of the split.

    The four results are passed in when they have already been computed in their own cells; calling
    `stage13(ctx)` on a fresh context recomputes them at the size cap() allows."""
    mr_ = stage13_mapreduce(ctx) if mr_ is None else mr_
    part_ = stage13_partition(ctx) if part_ is None else part_
    joi_ = stage13_join(ctx) if joi_ is None else joi_
    spd_ = stage13_speedup(ctx) if spd_ is None else spd_
    stage13_plot(mr_, part_, joi_, spd_)
    ctx["parallel"] = {
        "n_mr": mr_["n"], "workers": mr_["workers"], "t_mr": mr_["runs"][mr_["workers"]]["t_map"]
        + mr_["runs"][mr_["workers"]]["t_reduce"], "t_mr1": mr_["runs"][1]["t_map"] + mr_["runs"][1]["t_reduce"],
        "t_loop": mr_["loop"], "t_frame": mr_["frame"],
        "skew": part_["plain"]["skew (max/mean)"], "hot_share": part_["plain"]["hot share"],
        "skew_salted": part_["salted"]["skew (max/mean)"],
        "join_hash": joi_["t_hash"], "join_sortmerge": joi_["t_sortmerge"], "join_broadcast": joi_["t_broadcast"],
        "join_mem": joi_["mem"], "join_rows": joi_["rows"],
        "serial": spd_["serial"], "ceiling": spd_["ceiling"],
        "speedup": spd_["best"], "amdahl": float(spd_["table"]["Amdahl 1/(s + (1-s)/p)"].loc[spd_["best_p"]]),
        "procs": spd_["best_p"],
    }
    return ctx


ctx = stage13(ctx, mr_=mr, part_=part, joi_=joi, spd_=spd)
