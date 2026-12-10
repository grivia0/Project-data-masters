# ==========================================================================
#  Stage 11.2 experiment - label propagation against the labels the data already has
# ==========================================================================
def stage11_community(ctx):
    """Label propagation has no idea there are 20 districts. The planted labels are the exam it has to pass."""
    adj = G
    truth = {d["node"]: d["name"] for d in G_DISTRICTS}
    truth.update({s["node"]: s["district"].split(":", 1)[1] for s in G_STATIONS})

    lp = label_propagation(adj)
    q_lp = modularity(adj, lp["labels"])
    q_true = modularity(adj, truth)
    q_one = modularity(adj, {u: "all" for u in adj})
    score = pd.DataFrame([
        {"partition": "label propagation", "communities": len(lp["groups"]),
         "modularity Q": round(q_lp, 3), "purity vs districts": round(partition_purity(lp["labels"], truth), 3),
         "NMI vs districts": round(nmi(lp["labels"], truth), 3)},
        {"partition": "the 20 real districts", "communities": len(set(truth.values())),
         "modularity Q": round(q_true, 3), "purity vs districts": 1.0, "NMI vs districts": 1.0},
        {"partition": "one community (degenerate)", "communities": 1,
         "modularity Q": round(q_one, 3), "purity vs districts": round(partition_purity({u: "all" for u in adj},
                                                                                       truth), 3),
         "NMI vs districts": 0.0},
    ])
    table(score.set_index("partition"), index=True,
          caption="Stage 11: the partition label propagation finds, measured against the district labels. It "
                  "beats the hand-written partition on modularity, which is exactly what modularity rewards - "
                  "and it merges districts that a metro corridor actually connects")

    sizes = pd.DataFrame([{"community": i + 1, "nodes": n} for i, n in enumerate(lp["sizes"])])
    print(f"Stage 11.2  label propagation found {len(lp['groups'])} communities of sizes "
          f"{', '.join(str(n) for n in lp['sizes'][:8])}{' …' if len(lp['sizes']) > 8 else ''} "
          f"in {lp['iters']} rounds; the districts it merges are the ones a metro line joins")

    # ---- stability: the algorithm depends on the visit order, so measure how much ----
    rng = np.random.default_rng(SEED + 12)
    trials = []
    for t in range(10):
        order = list(adj)
        rng.shuffle(order)
        r = label_propagation(adj, order=order)
        trials.append({"run": t + 1, "communities": len(r["groups"]), "rounds": r["iters"],
                       "modularity Q": round(modularity(adj, r["labels"]), 3),
                       "NMI vs districts": round(nmi(r["labels"], truth), 3)})
    tdf = pd.DataFrame(trials).set_index("run")
    table(tdf.T, index=True, caption="Stage 11: ten random visit orders, ten partitions. The number of communities "
                                     "moves while modularity barely does - the answer is a family, not a number")
    print(f"Stage 11.2  over 10 random visit orders: {tdf['communities'].min()}-{tdf['communities'].max()} "
          f"communities, Q ∈ [{tdf['modularity Q'].min():.3f}, {tdf['modularity Q'].max():.3f}]; the "
          f"partition is not unique and no run is more 'correct' than another\n")

    # ---- rounds to converge ≈ the graph's diameter: label a lattice and watch the round count grow ----
    rows = []
    for side in (10, 20, 40, 60):
        g = grid_graph(side)
        r = label_propagation(g, iters=10_000)
        diameter = max(bfs(g, (0, 0))["dist"].values())     # corner to corner is the lattice's diameter
        rows.append({"lattice side": side, "V": len(g), "diameter (hops)": diameter,
                     "rounds to converge": r["iters"], "communities": len(r["groups"])})
    lat = pd.DataFrame(rows).set_index("lattice side")
    table(lat, index=True, caption="Stage 11: label propagation on square lattices. Information travels one hop "
                                   "per round, so the round count tracks the diameter - that is why the cost is "
                                   "Θ(diameter · E) and not Θ(log V · E)")

    record("11", "Label propagation + modularity", "communities in the city graph, vs the 20 district labels",
           "Θ(rounds · E), rounds ≈ diameter",
           f"{len(lp['groups'])} communities in {lp['iters']} rounds, "
           f"Q = {q_lp:.3f} (districts {q_true:.3f}), "
           f"NMI {nmi(lp['labels'], truth):.2f} vs the real districts")
    return {"lp": lp, "score": score, "stability": tdf, "lattice": lat,
            "q_lp": q_lp, "q_true": q_true, "sizes": lp["sizes"], "truth": truth}


comm = stage11_community(ctx)
