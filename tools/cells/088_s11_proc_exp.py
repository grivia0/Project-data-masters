# ==========================================================================
#  Stage 11.4 experiment - process mining on the view stream
# ==========================================================================
def stage11_process(ctx):
    """Sessions → directly-follows graph → α-model → fitness, on the 10⁶ view events."""
    views, ls_df = ctx["views"], ctx["listings"]
    n_events = min(cap(N, ctx["n"], floor=50_000), len(views))
    act_of = dict(zip(ls_df["listing_id"].to_numpy(), ls_df["type"].to_numpy(dtype=object)))
    sub = views.iloc[:n_events]
    user = sub["user_id"].to_numpy(dtype=np.int64)
    ts = pd.to_datetime(sub["time"]).to_numpy("datetime64[s]").astype(np.int64)
    act = sub["listing_id"].map(act_of).to_numpy(dtype=object)
    dwell = sub["seconds"].to_numpy(dtype=np.int64)

    built, t_build = timed(build_sessions, user, ts, act)
    dfg, t_dfg = timed(directly_follows, built["sessions"])
    model = alpha_miner(dfg["dfg"])
    fit = replay_fitness(dfg["dfg"], model)
    print(f"Stage 11.4  {n_events:,} events → {built['n_sessions']:,} sessions in {fmt_s(t_build)} "
          f"(Θ(E log E): the sort is the work), mean length {built['lengths'].mean():.2f}; the directly-follows "
          f"graph took {fmt_s(t_dfg)} over {len(dfg['dfg'])} distinct transitions")

    # ---- the directly-follows graph as a table: which transitions exist and how often ----
    total = sum(dfg["dfg"].values())
    rows = [{"from": a, "to": b, "count": c, "share of transitions": round(c / total, 1),
             "in α-model": "yes" if (a, b) in model["causal"] else ("loop" if (a, b) in model["loops"] else "no")}
            for (a, b), c in dfg["dfg"].most_common(10)]
    fdf = pd.DataFrame(rows)
    table(fdf, caption="Stage 11: the ten most frequent transitions between browsing activities. Two-way traffic "
                       "is not causality - the α-miner keeps only the one-way arcs, which is why a "
                       "directly-follows graph is not yet a process model")

    # ---- the model itself ----
    print(f"Stage 11.4  α-model: {len(model['causal'])} causal arcs out of {len(dfg['dfg'])} observed "
          f"transitions, {len(model['loops'])} two-way pairs dropped as loops/competition; arc-level fitness "
          f"{fit:.1%} = the share of observed transitions the model permits")
    print("            causality: " + ", ".join(f"{a} → {b}" for a, b in sorted(model["causal"])))

    # ---- fit: is the arc count a property of the data or of the sample size? ----
    rows = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        m = int(n_events * frac)
        b = build_sessions(user[:m], ts[:m], act[:m])
        g = directly_follows(b["sessions"])
        mod = alpha_miner(g["dfg"])
        rows.append({"events": m, "sessions": b["n_sessions"], "mean length": b["lengths"].mean(),
                     "distinct transitions": len(g["dfg"]), "causal arcs": len(mod["causal"]),
                     "fitness": replay_fitness(g["dfg"], mod)})
    fit_df = pd.DataFrame(rows).set_index("events")
    table(fit_df.round(3), index=True, caption="Stage 11: the same log, four prefixes. The number of distinct "
                                               "transitions saturates almost immediately - the process has five "
                                               "activities and 25 possible pairs, so a sample of a few thousand "
                                               "events already describes it completely")

    # ---- funnel and bottleneck ----
    funnel = session_funnel(built["lengths"], steps=(1, 2, 3, 5, 10))
    dwell_by = dwell_stats(act, dwell)
    fdf2 = pd.DataFrame([{"session depth ≥": k, "sessions": v,
                          "share": v / built["n_sessions"]} for k, v in funnel.items()])
    table(fdf2.set_index("session depth ≥"), index=True,
          caption="Stage 11: the browsing funnel. Every session starts with a view; the drop-off between depth 1 "
                  "and depth 2 is the number of buyers who looked at one flat and left")
    slow = max(dwell_by, key=dwell_by.get)
    print(f"Stage 11.4  median seconds per activity: "
          + ", ".join(f"{k} {v:.0f}" for k, v in sorted(dwell_by.items(), key=lambda kv: -kv[1]))
          + f" → browsing a {slow} is the bottleneck of the funnel")
    repeat = sum(c for (a, b), c in dfg["dfg"].items() if a == b)
    print(f"Stage 11.4  {repeat / total:.1%} of transitions stay on the same activity (buyers comparing flats of "
          f"one type, not switching), and sessions end on "
          f"{dfg['end'].most_common(1)[0][0]} in {dfg['end'].most_common(1)[0][1] / built['n_sessions']:.0%} "
          f"of cases\n")
    note = ("" if len(model["causal"]) else
            " (no causal arc: in this log the next activity is independent of the previous one, so the α-miner "
            "drops every pair as two-way traffic - a null result, and the correct one)")
    record("11", "Process mining (sessions, DFG, α-miner)", "sessionise the view events and replay the model",
           "Θ(E log E) sort + Θ(E) replay",
           f"{built['n_sessions']:,} sessions from {n_events:,} events in {fmt_s(t_build)}, "
           f"{len(model['causal'])} causal arcs, fitness {fit:.1%}, bottleneck = "
           f"{max(dwell_by, key=dwell_by.get)}{note}")
    return {"n_events": n_events, "sessions": built["n_sessions"], "mean_len": float(built["lengths"].mean()),
            "dfg": dict(dfg["dfg"]), "causal": model["causal"], "loops": model["loops"], "fit": fit,
            "fitness_df": fit_df, "funnel": funnel, "dwell": dwell_by, "start": dict(dfg["start"]),
            "end": dict(dfg["end"]), "t_build": t_build, "t_dfg": t_dfg, "repeat": repeat / total,
            "lengths": built["lengths"], "top": fdf}


proc = stage11_process(ctx)
