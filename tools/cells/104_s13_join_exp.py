# ==========================================================================
#  Stage 13.4 experiment - three joins of the same two tables
# ==========================================================================
def stage13_join(ctx):
    """views ⋈ listings (listing_id → district, price) by hash join, broadcast (map-side) join and sort-merge.

    All three must return exactly the same rows; the experiment measures what each costs in time and memory,
    which is the only thing that separates them."""
    listings = ctx["listings"]
    views = ctx["views"]
    n_j = int(min(cap(200_000, ctx["n"], floor=20_000), len(views)))
    small = list(zip(listings["listing_id"].to_numpy().tolist(), ctx["district_of_listing"].tolist(),
                     listings["price"].to_numpy().tolist()))
    big = list(zip(views["user_id"].to_numpy()[:n_j].tolist(), views["listing_id"].to_numpy()[:n_j].tolist(),
                   views["seconds"].to_numpy()[:n_j].tolist()))
    key_small = lambda r: r[0]                                       # noqa: E731  listing_id
    key_big = lambda r: r[1]                                         # noqa: E731  listing_id

    res = {}
    idx, t_hash = timed(join_hash, small, big, key_small, key_big)
    res["hash join (build on listings)"] = (idx, t_hash)
    sm, t_sm = timed(join_sortmerge, small, big, key_small, key_big)
    res["sort-merge join"] = (sm, t_sm)
    bc, t_bc = join_broadcast(small, big, key_small, key_big, p=min(4, CPU_COUNT))
    res["broadcast join (map-side, 4 workers)"] = (bc, t_bc)

    # ---- all three must agree, row for row, before any timing is worth reading ----
    ref = sorted(Counter((s[0], s[1], s[2], b[0], b[1], b[2]) for s, b in idx).items())
    for name, (rows_out, _t) in res.items():
        got = sorted(Counter((s[0], s[1], s[2], b[0], b[1], b[2]) for s, b in rows_out).items())
        assert got == ref, f"{name} disagrees with the hash join"

    # ---- memory: the build side of the hash join is what has to fit ----
    index = defaultdict(list)
    for r in small:
        index[key_small(r)].append(r)
    mem_index = size_of(index)

    jdf = pd.DataFrame([{"join": name, "rows out": len(rows_out), "time (ms)": t * 1e3,
                         "time / fastest": 0.0} for name, (rows_out, t) in res.items()]).set_index("join")
    jdf["time / fastest"] = jdf["time (ms)"] / jdf["time (ms)"].min()
    table(jdf.round(3), index=True,
          caption=f"Stage 13: {n_j:,} view rows joined to {len(small):,} listings, {len(ref):,} matching keys. "
                  f"The hash join is Θ(|small| + |big|) and wins when the build side fits in memory - "
                  f"{human(mem_index)} here. Sort-merge needs no memory at all and pays for it in the two sorts. "
                  f"The broadcast join removes the shuffle but *adds* a transfer: every joined row still has to "
                  f"come back through a pipe, and at this size that costs more than the shuffle it saved - it "
                  f"wins when the join is selective and the big side genuinely large, not here")

    print(f"Stage 13.2  joining {n_j:,} views to {len(small):,} listings: hash {t_hash * 1e3:,.1f} ms, "
          f"sort-merge {t_sm * 1e3:,.1f} ms, broadcast over {min(4, CPU_COUNT)} workers {t_bc * 1e3:,.1f} ms "
          f"({t_hash / t_bc:.2f}× the single-process hash join), build side {human(mem_index)}, "
          f"{len(ref):,} distinct keys produced {len(idx):,} joined rows")
    record("13", "Joins (hash / sort-merge / broadcast)",
           f"{n_j:,} views ⋈ {len(small):,} listings",
           "Θ(n + m) hash, Θ(n log n) sort-merge, no shuffle if broadcast",
           f"hash {t_hash * 1e3:,.1f} ms, sort-merge {t_sm * 1e3:,.1f} ms, broadcast {t_bc * 1e3:,.1f} ms; "
           f"build side {human(mem_index)}")
    return {"table": jdf, "n": n_j, "t_hash": t_hash, "t_sortmerge": t_sm, "t_broadcast": t_bc,
            "rows": len(idx), "mem": mem_index, "keys": len(ref), "n_small": len(small)}


joi = stage13_join(ctx)
