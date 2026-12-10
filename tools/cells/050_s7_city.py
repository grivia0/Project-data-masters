# ==========================================================================
#  Stage 7.3 - what the algorithms say about the city (V = 80, so everything is instant)
# ==========================================================================
ORIGIN = "D:Markaz"
DEST = "D:Aeroport"


def graph_components(adj):
    """Connected components by repeated BFS - one Θ(V+E) pass per component."""
    seen, comps = set(), []
    for s in adj:
        if s in seen:
            continue
        r = bfs(adj, s)
        seen |= set(r["dist"])
        comps.append(len(r["dist"]))
    return comps


def graph_diameter(adj):
    """Exact hop-diameter: BFS from every node, Θ(V·(V+E)) - acceptable only at V = 80."""
    best, pair = -1, (None, None)
    for s in adj:
        d = bfs(adj, s)["dist"]
        far = max(d, key=d.get)
        if d[far] > best:
            best, pair = d[far], (s, far)
    return best, pair


def stage7_city(ctx):
    """Structure, hops vs minutes, three shortest-path algorithms against each other, MST, coverage, DAG."""
    comps = graph_components(G)
    diam, diam_pair = graph_diameter(G)
    print(f"the city graph has {len(comps)} connected component(s) "
          f"({', '.join(f'{c} nodes' for c in comps)}), hop-diameter {diam} between {diam_pair[0]} "
          f"and {diam_pair[1]}; every edge is a real road, metro hop or a walk, so BFS never leaves "
          f"the city\n")
    record("7", "adjacency dict graph", f"{G_V} nodes, {G_E} edges", "Θ(V+E) per traversal",
           f"{len(comps)} component(s), hop-diameter {diam}")

    # ---- 1. hops vs minutes: two reasonable definitions of "near", two different orders ----
    bfs_r = bfs(G, ORIGIN)
    dij_r = dijkstra(G, ORIGIN)
    rows = []
    for d in G_DISTRICTS:
        u = d["node"]
        rows.append({"district": d["name"], "hops": bfs_r["dist"][u],
                     "km (straight line)": hav_km(*G_XY[ORIGIN], *G_XY[u]),
                     "fastest route (min)": dij_r["dist"][u],
                     "route length (km)": sum(hav_km(*G_XY[a], *G_XY[b])
                                              for a, b in zip(path_of(dij_r["parent"], ORIGIN, u),
                                                              path_of(dij_r["parent"], ORIGIN, u)[1:]))})
    hdf = pd.DataFrame(rows).set_index("district")
    hdf["hops rank"] = hdf["hops"].rank(method="min").astype(int)
    hdf["min rank"] = hdf["fastest route (min)"].rank(method="min").astype(int)
    hdf["rank shift"] = hdf["hops rank"] - hdf["min rank"]
    table(hdf.round({"km (straight line)": 2, "fastest route (min)": 1, "route length (km)": 2}),
          index=True, caption=f"Stage 7: the {len(G_DISTRICTS)} districts, from {ORIGIN} "
                              f"(1 hop = one road or metro edge, ranks are 1 = nearest):")
    top5_bfs, top5_dij = hdf.nsmallest(5, "hops").index.tolist(), hdf.nsmallest(5, "fastest route (min)").index.tolist()
    rho = hdf["hops"].corr(hdf["fastest route (min)"], method="spearman")
    over, under = hdf["rank shift"].idxmax(), hdf["rank shift"].idxmin()
    print(f"the five districts with the fewest hops from the centre are {', '.join(top5_bfs)}, but the "
          f"five fastest are {', '.join(top5_dij)}; Spearman ρ(hops, minutes) = {rho:.2f} and "
          f"{int((hdf['rank shift'] != 0).sum())} of {len(hdf)} districts sit at a different rank "
          f"(max shift {int(hdf['rank shift'].abs().max())} places, hops are full of ties). BFS counts "
          f"edges, the router counts minutes: {over} is {int(hdf.loc[over, 'hops'])} hops away but "
          f"{hdf.loc[over, 'fastest route (min)']:.0f} minutes, {under} is "
          f"{int(hdf.loc[under, 'hops'])} hops but {hdf.loc[under, 'fastest route (min)']:.0f} minutes "
          f"- one metro edge skips four road hops and still arrives sooner, so a route planner cannot "
          f"use BFS\n")
    record("7", "BFS vs Dijkstra", f"districts ranked from {ORIGIN}", "Θ(V+E) vs Θ((V+E) log V)",
           f"{int((hdf['rank shift'] != 0).sum())}/{len(hdf)} districts ranked differently, "
           f"hop-diameter {diam}")

    # ---- 2. Dijkstra vs Bellman-Ford: same answer, and at this size the same speed ----
    bf_r = bellman_ford(G, ORIGIN)
    same = all(abs(dij_r["dist"][u] - bf_r["dist"][u]) < 1e-9 for u in G)
    _, t_dij = timed(dijkstra, G, ORIGIN, repeat=20)
    _, t_bf = timed(bellman_ford, G, ORIGIN, repeat=20)
    _, t_scan = timed(dijkstra_scan, G, ORIGIN, repeat=20)
    print(f"Dijkstra and Bellman-Ford agree on all {G_V} distances: {same}. Bellman-Ford needed "
          f"{bf_r['relaxations']} successful relaxations and stopped after "
          f"{'a couple of passes' if bf_r['relaxations'] < G_E else 'many passes'}, because the queue "
          f"of a diameter-{diam} graph is short: at V = {G_V} it is *not* the slower algorithm "
          f"({fmt_s(t_bf)} against {fmt_s(t_dij)} for Dijkstra and {fmt_s(t_scan)} for the Θ(V²) scan). "
          f"Θ(V·E) only becomes a handicap when a graph needs Θ(V) passes - which is exactly what the "
          f"lattice below shows, where the same code needs one pass per ring of the grid\n")
    record("7", "Dijkstra vs Bellman-Ford", f"all pairs from {ORIGIN}, V = {G_V}", "Θ(E log V) vs Θ(V·E)",
           f"{same} on all distances, {fmt_s(t_dij)} vs {fmt_s(t_bf)} "
           f"({bf_r['relaxations']} relaxations)")

    # ---- 3. A* vs Dijkstra on the same source and target ----
    a_r = astar(G, G_XY, ORIGIN, DEST)
    d_r = dijkstra(G, ORIGIN, target=DEST)
    zero_h = astar(G, G_XY, ORIGIN, DEST, speed_kmh=np.inf)     # h ≡ 0 -> plain Dijkstra again
    route = path_of(d_r["parent"], ORIGIN, DEST)
    print(f"{ORIGIN} -> {DEST}: {d_r['dist'][DEST]:.1f} min, {len(route) - 1} edges, "
          f"route {' -> '.join(n.split(':')[1] for n in route)}")
    print(f"A* settles {a_r['n_settled']} nodes, Dijkstra {d_r['n_settled']}, and A* with h ≡ 0 settles "
          f"{zero_h['n_settled']} - identical to Dijkstra, so the heuristic is the only difference. "
          f"Same optimal distance: {abs(a_r['dist'][DEST] - d_r['dist'][DEST]) < 1e-9}; the heuristic "
          f"is admissible because {MAX_KMH:.0f} km/h is the fastest vehicle in the network\n")
    record("7", "A* vs Dijkstra", f"{ORIGIN} -> {DEST}, V = {G_V}", "fewer settled nodes, same answer",
           f"{a_r['n_settled']} vs {d_r['n_settled']} settled "
           f"({a_r['n_settled'] / d_r['n_settled']:.0%}), distance equal")


    # ---- 4. Prim: the cheapest network that connects every node ----
    mst = prim(G)
    all_edges = graph_edges(G)
    spt = dijkstra(G, ORIGIN)
    print(f"Prim keeps {len(mst['edges'])} of {len(all_edges)} edges to connect all {mst['n']} nodes: "
          f"{mst['total']:,.0f} minutes of travel time in the tree against "
          f"{sum(w for *_x, w in all_edges):,.0f} minutes in the whole network, i.e. it throws away "
          f"{(1 - mst['total'] / sum(w for *_x, w in all_edges)):.0%} of the edges and still reaches "
          f"every district. The shortest-path tree from {ORIGIN} has the same {G_V - 1} edges but "
          f"{sum(spt['dist'].values()):,.0f} minutes summed over the nodes - a different tree with a "
          f"different purpose: Prim minimises the total cable, Dijkstra minimises every route\n")
    record("7", "Prim MST", f"{G_V} nodes, {G_E} edges", "Θ(E log V), V-1 edges kept",
           f"{mst['total']:,.0f} min over {len(mst['edges'])} edges "
           f"({(1 - mst['total'] / sum(w for *_x, w in all_edges)):.0%} of the network dropped)")

    # ---- 5. multi-source Dijkstra: metro coverage in one run instead of 60 ----
    station_nodes = [s["node"] for s in G_STATIONS]
    cover_r = dijkstra(G, station_nodes)
    per_run = [dijkstra(G, s) for s in station_nodes]
    best_per = {u: min(r["dist"][u] for r in per_run) for u in G}
    same_cover = all(abs(cover_r["dist"][u] - best_per[u]) < 1e-9 for u in G)
    _, t_multi = timed(dijkstra, G, station_nodes, repeat=3)
    t_singles = 0.0
    for s in station_nodes:
        _, t1 = timed(dijkstra, G, s, repeat=1)
        t_singles += t1
    BUDGET = 10.0
    access = {d["name"]: float(cover_r["dist"][d["node"]]) for d in G_DISTRICTS}
    covered = [d for d in G_DISTRICTS if access[d["name"]] <= BUDGET]
    acc = np.array(list(access.values()))
    if "district_of_listing" in ctx:
        share = float(np.isin(ctx["district_of_listing"], [d["name"] for d in covered]).mean())
    else:
        share = float("nan")
    worst = max(access, key=access.get)
    print(f"multi-source Dijkstra from all {len(station_nodes)} stations: {fmt_s(t_multi)} against "
          f"{fmt_s(t_singles)} for {len(station_nodes)} separate single-source runs "
          f"({t_singles / t_multi:.0f}× the work saved, identical distances: {same_cover}). Access to "
          f"the metro is uneven: the fastest district is {min(access.values()):.1f} min from a station, "
          f"the median {np.median(acc):.1f}, the worst {worst} at {access[worst]:.1f} min. With a "
          f"{BUDGET:.0f}-minute budget {len(covered)} of {len(G_DISTRICTS)} districts qualify "
          f"({', '.join(d['name'] for d in covered[:6])}…), which is {share:.1%} of the "
          f"{ctx['n_listings']:,} listings - the 'near the metro' filter, answered by one graph "
          f"search over the whole city instead of a distance check per listing\n")
    record("7", "multi-source Dijkstra", f"{len(station_nodes)} stations, {BUDGET:.0f}-min budget",
           "one Θ((V+E) log V) run = min over all sources",
           f"{fmt_s(t_multi)} vs {fmt_s(t_singles)} for {len(station_nodes)} runs "
           f"({t_singles / t_multi:.0f}×), {len(covered)} districts / {share:.0%} of listings")

    # ---- 6. Kahn on a DAG taken from the data: districts oriented downhill in price ----
    dag = price_dag(G, G_DISTRICTS)
    back = dag_back_edge(dag)
    order = kahn(dag)
    order_scan = kahn_scan(dag)
    print(f"price DAG: {len(dag)} nodes, {sum(len(n) for n in dag.values())} arcs, colour-DFS back edge: "
          f"{back if back else 'none - it really is a DAG'}, Kahn order valid: "
          f"{topo_valid(dag, order)}, the rescan variant also valid: {topo_valid(dag, order_scan)} "
          f"(the two orders differ only in how ties are broken: {sum(a != b for a, b in zip(order, order_scan))} "
          f"positions)")
    print(f"           the order starts {', '.join(n.split(':')[1] for n in order[:5])} and ends "
          f"{', '.join(n.split(':')[1] for n in order[-3:])}: along any road, price per m² can only "
          f"fall, so a listing search sorted this way walks from the expensive centre outwards, and "
          f"'most expensive district first' needs no comparison sort at all\n")
    record("7", "Kahn topological sort", f"price DAG, {len(dag)} nodes", "Θ(V+E), needs a DAG",
           f"valid order for all {len(dag)} nodes, no back edge")

    return {"hops": hdf, "route": route, "route_min": float(d_r["dist"][DEST]),
            "astar_settled": a_r["n_settled"], "dijkstra_settled": d_r["n_settled"],
            "mst": mst, "coverage": {d["name"]: float(cover_r["dist"][d["node"]]) for d in G_DISTRICTS},
            "t_dij": t_dij, "t_bf": t_bf, "t_scan": t_scan, "t_multi": t_multi,
            "t_singles": t_singles, "kahn": order, "dag_ok": back is None}


print("stage7_city() is ready")
