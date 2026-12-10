# ==========================================================================
#  Stage 11.5 - the figure: four views of the same 80-node network
# ==========================================================================
def stage11_plot(cent, comm, flow, proc):
    """Betweenness vs degree, PageRank convergence, the communities on the map, and the min cut."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    short = lambda u: u.split(":", 1)[1] if ":" in u else u                     # noqa: E731

    # ---- (0,0) the two centralities disagree: degree buys you nothing on its own ----
    deg = np.array([cent["deg"][u] for u in cent["deg"]])
    bet = np.array([cent["betw"][u] for u in cent["deg"]])
    ax[0, 0].scatter(deg, np.maximum(bet, 0.1), s=24, alpha=0.75, color="tab:blue")
    for u in sorted(cent["betw"], key=lambda x: -cent["betw"][x])[:4]:
        ax[0, 0].annotate(short(u), (cent["deg"][u], max(cent["betw"][u], 0.1)), fontsize=8,
                          xytext=(4, 4), textcoords="offset points")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("degree (neighbours)")
    ax[0, 0].set_ylabel("betweenness, log scale")
    ax[0, 0].set_title(f"Four measures, one network\n"
                       f"rank correlation degree↔betweenness {rank_corr(cent['deg'], cent['betw']):.2f}, "
                       f"closeness↔PageRank {rank_corr(cent['close'], cent['pr']['rank']):.2f}")

    # ---- (0,1) power iteration converges geometrically at rate d ----
    res = np.array(cent["pr"]["residual"])
    ax[0, 1].semilogy(np.arange(1, res.size + 1), res, "o-", ms=3, label="‖r₍ₖ₊₁₎ − r₍ₖ₎‖₁")
    ax[0, 1].semilogy(np.arange(1, res.size + 1), res[0] * 0.85 ** np.arange(res.size), "--",
                      color="0.5", label="0.85ᵏ reference (damping = 0.85)")
    ax[0, 1].set_xlabel("iteration")
    ax[0, 1].set_ylabel("L1 residual, log scale")
    ax[0, 1].set_title(f"PageRank by power iteration: {cent['pr']['iters']} rounds to 1e-13\n"
                       f"cost Θ(iters·E); the straight line on a log axis is the guarantee")
    ax[0, 1].legend(fontsize=8)

    # ---- (1,0) the communities label propagation found, drawn on the city ----
    for u, v, _w in graph_edges(G):
        ax[1, 0].plot([G_XY[u][1], G_XY[v][1]], [G_XY[u][0], G_XY[v][0]], "-", color="0.85", lw=0.8, zorder=1)
    groups = sorted(comm["lp"]["groups"].values(), key=len, reverse=True)
    for i, members in enumerate(groups):
        ax[1, 0].scatter([G_XY[m][1] for m in members], [G_XY[m][0] for m in members], s=26,
                         color=f"C{i % 10}", zorder=3, label=f"community {i + 1} ({len(members)})")
    ax[1, 0].scatter([d["lon"] for d in G_DISTRICTS], [d["lat"] for d in G_DISTRICTS], s=90, marker="s",
                     facecolor="none", edgecolor="k", lw=0.9, zorder=4, label="20 district centres")
    ax[1, 0].set_xlabel("longitude")
    ax[1, 0].set_ylabel("latitude")
    ax[1, 0].set_title(f"Label propagation: {len(groups)} communities in {comm['lp']['iters']} rounds\n"
                       f"Q = {comm['q_lp']:.3f} against {comm['q_true']:.3f} for the 20 real districts")
    ax[1, 0].legend(fontsize=7, loc="best")

    # ---- (1,1) max flow, and why one widened arc buys nothing ----
    g = flow["gain"]
    labels = ["as built", "double the\nwidest cut arc", "double every\ncut arc"]
    bars = ax[1, 1].bar(labels, g["max flow (buyers/min)"], color=["tab:gray", "tab:orange", "tab:green"])
    for b, v in zip(bars, g["max flow (buyers/min)"]):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax[1, 1].set_ylabel("max flow into the hub, buyers/min")
    ax[1, 1].set_title(f"Min cut = {len(flow['cut']['edges'])} arcs, {flow['cut']['capacity']:.0f} buyers/min\n"
                       f"Edmonds–Karp: {flow['augments']} augmenting paths")
    ax[1, 1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("tab:gray", "tab:orange", "tab:green")],
                    labels=[f"{l}: {c}" for l, c in zip(labels, g["change"])], fontsize=8, loc="lower right")

    fig.suptitle("Stage 11 — centrality, communities, and the capacity of the city", fontsize=13)
    fig.tight_layout()
    save_plot(fig, "stage11_graphs.png")


def stage11(ctx, cent=None, comm=None, flow=None, proc=None):
    """Stage 11: collect what the four experiments measured, then draw the figure.

    The four results are passed in when they have already been computed in their own cells; calling
    `stage11(ctx)` on a fresh context recomputes them at the size cap() allows."""
    cent = stage11_central(ctx) if cent is None else cent
    comm = stage11_community(ctx) if comm is None else comm
    flow = stage11_flow(ctx) if flow is None else flow
    proc = stage11_process(ctx) if proc is None else proc
    stage11_plot(cent, comm, flow, proc)
    ctx["graph_analysis"] = {
        "top_node": cent["top_node"], "hit": cent["hit"], "crit_deg_betw": rank_corr(cent["deg"], cent["betw"]),
        "communities": len(comm["lp"]["groups"]), "q_lp": comm["q_lp"], "q_true": comm["q_true"],
        "flow": flow["value"], "cut": flow["cut"]["capacity"], "cut_arcs": len(flow["cut"]["edges"]),
        "flow_one": flow["one"], "flow_all": flow["allw"],
        "greedy_gap": int(flow["matching"]["extra found by augmenting"].sum()),
        "sessions": proc["sessions"], "fitness": proc["fit"], "bottleneck": max(proc["dwell"], key=proc["dwell"].get),
        "t_central": sum(cent["times"][k] for k in ("degree", "closeness", "betweenness", "pagerank")),
        "t_flow": flow["t_flow"], "t_sessions": proc["t_build"],
    }
    return ctx


ctx = stage11(ctx, cent, comm, flow, proc)