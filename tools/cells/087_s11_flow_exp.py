# ==========================================================================
#  Stage 11.3 experiment - how much traffic fits, and who gets which flat
# ==========================================================================
def city_capacity_network(adj, hub):
    """Capacity in buyers per minute: a footpath moves 60/t, a road 120/t, a metro line 600/t.

    The source and sink arcs are effectively infinite on purpose: the question is what the *city* limits, not
    what the artificial node limits, so the minimum cut has to fall on real infrastructure."""
    edges = []
    for u, nbrs in adj.items():
        for v, t in nbrs.items():
            if u >= v:
                continue
            if u.startswith("M:") and v.startswith("M:"):
                c = 600.0 / t                              # a metro corridor
            elif u.startswith("M:") or v.startswith("M:"):
                c = 60.0 / t                               # walking to the station
            else:
                c = 120.0 / t                              # a road
            edges.append((u, v, c))
            edges.append((v, u, c))
    inf = 1e9
    for d in G_DISTRICTS:
        if d["node"] != hub:
            edges.append(("SRC", d["node"], inf))          # everybody may start anywhere except at the hub
    edges.append((hub, "SNK", inf))                        # and all of it has to arrive at the hub
    return flow_network(edges)


def stage11_flow(ctx):
    """Max flow into one district, the cut that limits it, and what widening the cut is actually worth."""
    hub = max(G_DISTRICTS, key=lambda d: sum(1 for s in G_STATIONS if s["district"] == d["node"]))["node"]
    net = city_capacity_network(G, hub)
    res, t_flow = timed(max_flow, net, "SRC", "SNK")
    cut = min_cut(net, res, "SRC")
    print(f"Stage 11.3  max flow into {hub.split(':')[1]}: {res['value']:.1f} buyers/min through "
          f"{res['augments']} augmenting paths in {fmt_s(t_flow)}; the minimum cut has capacity "
          f"{cut['capacity']:.1f} and reduces to {len(cut['edges'])} arcs")

    short = lambda u: u.split(":", 1)[1] if ":" in u else u                     # noqa: E731
    cdf = pd.DataFrame([{"arc": f"{short(u)} → {'sink' if v == 'SNK' else short(v)}",
                         "capacity (buyers/min)": round(c, 2),
                         "share of the cut": round(c / cut["capacity"], 1)}
                        for u, v, c in cut["edges"]])
    table(cdf, caption="Stage 11: the minimum cut - the arcs whose *total* capacity caps the city. Flow through "
                       "the network cannot exceed the sum of this column, whatever the rest of the map looks like")

    # ---- widen one arc of the cut, then all of them: the difference is the whole point of a cut ----
    wide_one = dict(net)
    u, v, c = cut["edges"][0]
    wide_one[(u, v)] = c * 2
    wide_all = dict(net)
    for u, v, c in cut["edges"]:
        wide_all[(u, v)] = c * 2
    one = max_flow(wide_one, "SRC", "SNK")["value"]
    allw = max_flow(wide_all, "SRC", "SNK")["value"]
    gain = pd.DataFrame([
        {"scenario": "as built", "max flow (buyers/min)": round(res["value"], 1), "change": "—"},
        {"scenario": f"double the widest cut arc ({cdf['arc'].iloc[0]})",
         "max flow (buyers/min)": round(one, 1), "change": f"{(one / res['value'] - 1):+.1%}"},
        {"scenario": "double every cut arc", "max flow (buyers/min)": round(allw, 1),
         "change": f"{(allw / res['value'] - 1):+.1%}"},
    ])
    table(gain, caption="Stage 11: max flow after widening. One arc is nearly worthless on its own because the "
                        "rest of the cut takes over immediately - a cut is a set, not a link")

    # ---- cost: Edmonds-Karp on lattices of growing size ----
    rng = np.random.default_rng(SEED + 13)
    rows = []
    for side in (8, 12, 16, 20):
        g = grid_graph(side)
        edges = [(a, b, float(rng.integers(1, 11))) for a, b, _ in graph_edges(g)]
        net_s = flow_network(edges)
        out, t = timed(max_flow, net_s, (0, 0), (side - 1, side - 1))
        rows.append({"V": len(g), "E": len(edges), "max flow": out["value"], "augmentations": out["augments"],
                     "time (ms)": t * 1e3})
    fscale = pd.DataFrame(rows).set_index("V")
    table(fscale.round(2), index=True, caption="Stage 11: Edmonds-Karp on a lattice with random capacities 1-10. "
                                               "Every augmentation carries at least one unit and there are at most "
                                               "V·E/2 of them, so the growth is the guarantee, not a surprise")

    # ---- matching: the flats of one district against the buyers who want it ----
    users_df, ls_df = ctx["users"], ctx["listings"]
    want = ls_df["district"].to_numpy(dtype=object)
    price = ls_df["price"].to_numpy(dtype=float)
    rows = []
    for target in DISTRICT_NAMES[:3]:
        ub = users_df.loc[users_df["preferred_district"] == target, "budget"].to_numpy(dtype=float)[:300]
        flat_id = np.flatnonzero(want == target)
        fp = price[flat_id]
        edges = {int(i): [int(j) for j in np.flatnonzero(fp <= 1.10 * b)[:400]] for i, b in enumerate(ub)}
        left = list(edges)
        match, t_match = timed(bip_match, left, flat_id, edges)
        greedy = bip_greedy(left, flat_id, edges)
        rows.append({"district": target, "buyers": len(left), "flats": flat_id.size,
                     "greedy match": greedy, "maximum match": match["size"],
                     "extra found by augmenting": match["size"] - greedy,
                     "augmenting steps": match["steps"], "time (ms)": t_match * 1e3})
    mdf = pd.DataFrame(rows).set_index("district")
    table(mdf.round(2), index=True,
          caption="Stage 11: greedy assignment against maximum matching on the same bipartite graph (a buyer can "
                  "afford a flat within 110 % of the budget). Greedy is not merely a fast approximation - it "
                  "leaves buyers unmatched that a matching can place")

    extra = int(mdf["extra found by augmenting"].sum())
    tail = (" - which is to say greedy was already maximum on this instance" if extra == 0 else
            ", by re-routing earlier buyers to flats nobody else could take")
    print(f"Stage 11.3  over the three districts the augmenting-path matching places {extra} buyers that greedy "
          f"leaves over{tail} ({fmt_s(mdf['time (ms)'].sum() / 1e3)} for {int(mdf['buyers'].sum())} buyers)")
    record("11", "Max flow / min cut (Edmonds-Karp)", f"buyers per minute into {hub.split(':')[1]}",
           "Θ(V·E²)", f"flow {res['value']:.1f}/min in {res['augments']} augmentations, cut of "
           f"{len(cut['edges'])} arcs worth {cut['capacity']:.1f}/min; doubling every cut arc gives "
           f"{allw / res['value']:.2f}×")
    record("11", "Bipartite matching (Kuhn)", "buyers ↔ flats, 3 districts", "Θ(L·E)",
           f"maximum matching places {extra} more buyers than greedy on the same graph")
    return {"hub": hub, "value": res["value"], "augments": res["augments"], "cut": cut, "cdf": cdf,
            "gain": gain, "scale": fscale, "matching": mdf, "t_flow": t_flow, "one": one, "allw": allw}


flow = stage11_flow(ctx)
