# ==========================================================================
#  Stage 7.5 - the figure: the network on the map, and the price of the priority queue
# ==========================================================================
def stage7_plot(city, scale):
    """Two panels: the city graph with the fastest centre -> airport route, and the scaling curves."""
    sdf = scale["scale"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    for u, v, w in graph_edges(G):
        if u.startswith("D:") and v.startswith("D:"):
            ax[0].plot([G_XY[u][1], G_XY[v][1]], [G_XY[u][0], G_XY[v][0]], "-", color="0.6", lw=1.2,
                       zorder=1)
        elif u.startswith("M:") and v.startswith("M:"):
            k = next(s["line"] for s in G_STATIONS if s["node"] == u)
            ax[0].plot([G_XY[u][1], G_XY[v][1]], [G_XY[u][0], G_XY[v][0]],
                       "-", color=f"C{k}", lw=2.0, alpha=0.85, zorder=2)
    route = city["route"]
    ax[0].plot([G_XY[n][1] for n in route], [G_XY[n][0] for n in route], "-o", color="tab:orange",
               lw=3, ms=5, zorder=4, label=f"fastest route, {city['route_min']:.0f} min")
    ax[0].scatter([s["lon"] for s in G_STATIONS], [s["lat"] for s in G_STATIONS], s=14, color="0.25",
                  zorder=3, label=f"{len(G_STATIONS)} metro stations")
    ax[0].scatter([d["lon"] for d in G_DISTRICTS], [d["lat"] for d in G_DISTRICTS], s=90, marker="s",
                  color="tab:red", zorder=5, label=f"{len(G_DISTRICTS)} district centres")
    for i, d in enumerate(G_DISTRICTS):
        ax[0].annotate(d["name"], (d["lon"], d["lat"]), fontsize=5.5,
                       xytext=(2, 4 if i % 2 else -8), textcoords="offset points", zorder=6)
    ax[0].set_xlabel("longitude"); ax[0].set_ylabel("latitude")
    ax[0].set_title("districts (roads), metro lines, and the fastest route\nA* settled "
                    f"{city['astar_settled']} of {city['dijkstra_settled']} nodes that Dijkstra did")
    ax[0].legend(fontsize=7, loc="lower left")
    ax[1].loglog(sdf.index, sdf["BFS (ms)"], "o-", label="BFS: Θ(V+E)")
    ax[1].loglog(sdf.index, sdf["Dijkstra + heap (ms)"], "s-", label="Dijkstra + heap: Θ(E log V)")
    ax[1].loglog(sdf.index, sdf["Dijkstra + Θ(V) scan (ms)"], "^-", label="Dijkstra + scan: Θ(V²)")
    v = sdf.index.to_numpy()
    ax[1].loglog(v, sdf["BFS (ms)"].to_numpy()[0] * (v / v[0]), "k--", lw=0.9, label="slope 1 reference")
    ax[1].loglog(v, sdf["Dijkstra + Θ(V) scan (ms)"].to_numpy()[0] * (v / v[0]) ** 2, "k:",
                 lw=0.9, label="slope 2 reference")
    ax[1].set_xlabel("V (nodes)"); ax[1].set_ylabel("time, ms")
    ax[1].set_title("one Dijkstra run on a lattice (E ≈ 2V)")
    ax[1].legend(fontsize=8)
    save_plot(fig, "stage7_graphs.png")


def stage7(ctx):
    """Stage 7: build the city graph, run the eight algorithms on it, then push them to scale."""
    city = stage7_city(ctx)
    scale = stage7_scale(ctx)
    stage7_plot(city, scale)
    ctx["graph"] = {"V": G_V, "E": G_E, "hops": city["hops"], "mst_min": city["mst"]["total"],
                    "coverage": city["coverage"], "scale": scale["scale"], "kahn": city["kahn"],
                    "route": city["route"]}
    return ctx


ctx = stage7(ctx)
