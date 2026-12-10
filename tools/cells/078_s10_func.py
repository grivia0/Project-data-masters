# ==========================================================================
#  Stage 10.5 - the figure: retrieval, similarity, and space
# ==========================================================================
def stage10_plot(search, dup, near, win):
    """Index vs scan, the LSH S-curve with the measured operating point, kd-tree growth, R-tree zoom."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    q = search["qres"]
    x = np.arange(len(q))
    ax[0, 0].bar(x - 0.2, q["index (µs)"], 0.4, label="inverted index + TF-IDF")
    ax[0, 0].bar(x + 0.2, q["scan (µs)"], 0.4, label="scan over every document")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xticks(x)
    ax[0, 0].set_xticklabels([qq.replace(" ", "\n") for qq in q.index], fontsize=8)
    ax[0, 0].set_ylabel("query time, µs (log scale)")
    ax[0, 0].set_title(f"{search['n_docs']:,} descriptions, {search['info']['terms']} terms, "
                       f"{human(search['info']['bytes'])} index\n"
                       f"median {q['speedup'].median():.0f}x faster, same hits and same order")
    ax[0, 0].legend(fontsize=8)

    js = np.linspace(0, 1, 200)
    for (bands, rows), row in dup["curve"].iterrows():
        ship = (bands, rows) == dup["op"]
        ax[0, 1].plot(js, [lsh_prob(j, bands, rows) for j in js], lw=2.0 if ship else 1.0,
                      label=f"{bands}×{rows}" + ("  (shipped)" if ship else ""))
    ax[0, 1].axvline(0.40, color="k", ls=":", lw=0.9)
    ax[0, 1].axvline(dup["jm"], color="0.4", ls="--", lw=0.9)
    ax[0, 1].text(dup["jm"] + 0.01, 0.45, f"measured mean J = {dup['jm']:.2f}", fontsize=8,
                  color="0.3", rotation=90)
    ax[0, 1].text(0.02, 0.05, f"J ≥ 0.40 = duplicate", fontsize=8, color="k")
    ax[0, 1].set_ylim(-0.02, 1.05)
    ax[0, 1].set_xlabel("true Jaccard similarity J")
    ax[0, 1].set_ylabel("P(pair becomes a candidate)")
    ax[0, 1].set_title(f"MinHash + LSH over {dup['n']:,} descriptions\n"
                       f"{dup['truth']} planted duplicates, 64-row signatures")
    ax[0, 1].legend(fontsize=7.5, title="bands × rows", loc="upper left")

    g = near["growth"]
    ax[1, 0].loglog(g.index, g["full scan (µs)"], "o-", label="scan every point")
    ax[1, 0].loglog(g.index, g["kd-tree (µs)"], "s-", label="kd-tree, pruned search")
    ax[1, 0].set_xlabel("listings in the tree")
    ax[1, 0].set_ylabel("µs per 5-nearest query")
    share = ax[1, 0].twinx()
    share.semilogx(g.index, g["visit share"] * 100, "^:", color="0.55", lw=1.2)
    share.set_ylabel("points the tree reads, % of n", color="0.4")
    share.tick_params(axis="y", colors="0.4")
    share.set_ylim(0, max(6, g["visit share"].max() * 120))
    ax[1, 0].set_title(f"kd-tree over {near['n']:,} coordinates, "
                       f"{near['visits'].mean() / near['n']:.1%} of the data touched\n"
                       f"{near['t_scan'] / near['t_kd']:.1f}x the speed of a vectorised scan")
    ax[1, 0].legend(fontsize=8, loc="upper left")

    w = win["win"]
    ax[1, 1].loglog(w.index, w["mask scan (µs)"], "o-", label="mask over all points")
    ax[1, 1].loglog(w.index, w["kd-tree (µs)"], "s-", label="kd-tree range search")
    ax[1, 1].loglog(w.index, w["R-tree (µs)"], "d-", label="R-tree window query")
    ax[1, 1].loglog(w.index, w["nodes visited"], ":", color="0.5", label="R-tree nodes visited")
    ax[1, 1].set_xlabel("window area, km² (log scale)")
    ax[1, 1].set_ylabel("query time, µs (log scale)")
    ax[1, 1].set_title(f"R-tree over {win['n']:,} listings: {win['shape'][0]:,} nodes, "
                       f"height {win['shape'][2]}\n"
                       f"{w['nodes visited'].iloc[0]:.0f} nodes visited for the tightest window, "
                       f"{w['nodes visited'].iloc[-1]:.0f} for the widest")
    ax[1, 1].legend(fontsize=8)

    fig.tight_layout()
    save_plot(fig, "stage10_index.png")


def stage10(ctx):
    """Stage 10: an inverted index, MinHash + LSH and two spatial indexes over the same listings."""
    search = stage10_search(ctx)
    dup = stage10_dup(ctx)
    near = stage10_near(ctx)
    win = stage10_window(ctx)
    stage10_plot(search, dup, near, win)
    ctx["search"] = {
        "n_docs": search["n_docs"], "terms": search["info"]["terms"],
        "t_build": search["t_build"], "index_us": float(search["qres"]["index (µs)"].median()),
        "scan_us": float(search["qres"]["scan (µs)"].median()),
        "speedup": float(search["qres"]["speedup"].median()),
    }
    ctx["dup"] = {"n": dup["n"], "planted": dup["truth"],
                  "recall": float(dup["curve"]["recall"].max()),
                  "candidates": int(dup["curve"].loc[dup["op"], "candidates"]),
                  "all_pairs": dup["all_pairs"]}
    ctx["near"] = {"n": near["n"], "share": float(near["visits"].mean() / near["n"]),
                   "speedup": float(near["t_scan"] / near["t_kd"]),
                   "build": near["t_build"]}
    ctx["rtree"] = {"n": win["n"], "nodes": win["shape"][0], "height": win["shape"][2],
                    "us": float(win["win"]["R-tree (µs)"].iloc[0]),
                    "scan_us": float(win["win"]["mask scan (µs)"].iloc[0])}
    return ctx


ctx = stage10(ctx)
