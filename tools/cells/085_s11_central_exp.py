# ==========================================================================
#  Stage 11.1 experiment - four centralities, their disagreement, and one closure
# ==========================================================================
def stage11_central(ctx):
    """Degree, closeness, betweenness and PageRank on the same 80-node graph, plus what closing the top node costs."""
    adj = G
    districts = [d["node"] for d in G_DISTRICTS]
    name = lambda u: u.split(":", 1)[1] if ":" in u else u               # noqa: E731  "D:Markaz" -> "Markaz"

    deg, t_deg = timed(centrality_degree, adj, repeat=3)
    close, t_close = timed(centrality_closeness, adj)
    betw, t_betw = timed(centrality_betweenness, adj)
    pr, t_pr = timed(pagerank, adj)
    rank = pr["rank"]

    # ---- the same page as a table: the three measures side by side, ranked by betweenness ----
    order = sorted(adj, key=lambda u: -betw[u])
    rows = []
    for i, u in enumerate(order[:6], 1):
        rows.append({"rank": i, "node": name(u), "kind": "district" if u in districts else "station",
                     "degree": deg[u], "closeness": round(close[u], 3),
                     "betweenness": round(betw[u], 1), "pagerank %": round(100 * rank[u], 2)})
    top = pd.DataFrame(rows)
    table(top, caption="Stage 11: the six most-between nodes of the city graph. Degree is a poor guide - the "
                       "node every corridor crosses is not the node with the most neighbours, and PageRank "
                       "points somewhere else again")

    # ---- do the four measures agree at all? Spearman over all 80 nodes ----
    agree = pd.DataFrame([
        {"pair": "degree vs betweenness", "rank correlation": round(rank_corr(deg, betw), 3)},
        {"pair": "degree vs PageRank", "rank correlation": round(rank_corr(deg, rank), 3)},
        {"pair": "closeness vs betweenness", "rank correlation": round(rank_corr(close, betw), 3)},
        {"pair": "closeness vs PageRank", "rank correlation": round(rank_corr(close, rank), 3)},
    ])
    table(agree, caption="Rank agreement between the four measures on the same graph: the closeness of "
                         "agreement is the message - they are four different questions about one network")

    # ---- cost: Brandes did with V BFS runs what the naive definition would need V² of ----
    one, t_one = median_time(bfs, adj, districts[0], repeat=3)
    all_pairs = t_one * len(adj) * (len(adj) - 1) / 2
    print(f"Stage 11.1  one BFS: {fmt_s(t_one)};  betweenness needed {len(adj)} BFS runs in {fmt_s(t_betw)}, "
          f"the all-pairs definition would need {len(adj) * (len(adj) - 1) // 2} (~{fmt_s(all_pairs)}): "
          f"{all_pairs / t_betw:.0f}× saved by Brandes' dependency accumulation")

    # ---- resilience: remove the top node, measure the average district-to-district hop count ----
    base, _ = mean_hop_distance(adj, districts)
    cut, broken = mean_hop_distance(graph_without(adj, order[0]), districts)
    rng = np.random.default_rng(SEED + 11)
    pool = [u for u in adj if u != order[0]]
    random_cuts = []
    for _ in range(20):
        d, _u = mean_hop_distance(graph_without(adj, pool[int(rng.integers(0, len(pool)))]), districts)
        random_cuts.append(d / base - 1.0)
    hit = cut / base - 1.0
    print(f"Stage 11.1  average district-to-district trip: {base:.3f} hops. Closing {name(order[0])} makes it "
          f"{cut:.3f} ({hit:+.1%}, {broken} pairs disconnected); closing a random node instead: "
          f"{np.mean(random_cuts):+.2%} on average over 20 draws")

    # ---- personalised PageRank: teleport only into one district and watch the ranking from there ----
    vec = np.zeros(len(pr["nodes"]))
    vec[pr["nodes"].index(G_DISTRICTS[0]["node"])] = 1.0
    pers = pagerank(adj, personal=vec)
    near = [name(u) for u in sorted(districts, key=lambda u: -pers["rank"][u]) if u != G_DISTRICTS[0]["node"]][:3]
    print(f"Stage 11.1  PageRank converged in {pr['iters']} iterations (residual {pr['residual'][-1]:.1e}); "
          f"teleporting only into {G_DISTRICTS[0]['name']} re-ranks its three nearest districts as "
          f"{', '.join(near)}")

    t_all = t_deg + t_close + t_betw + t_pr
    record("11", "Centrality (degree / closeness / betweenness / PageRank)", "rank the 80 nodes of the city graph",
           "Θ(V+E) / Θ(V(V+E)) / Θ(VE) / Θ(iters·E)",
           f"all four in {fmt_s(t_all)}; closing the top-betweenness node costs {hit:+.1%} on the average "
           f"district-to-district trip")
    return {"top": top, "agree": agree, "deg": deg, "close": close, "betw": betw, "pr": pr,
            "times": {"degree": t_deg, "closeness": t_close, "betweenness": t_betw, "pagerank": t_pr,
                      "one_bfs": t_one, "all_pairs": all_pairs},
            "base": base, "cut": cut, "hit": hit, "random": float(np.mean(random_cuts)),
            "personal": pers, "personal_from": G_DISTRICTS[0]["node"], "top_node": order[0]}


cent = stage11_central(ctx)
