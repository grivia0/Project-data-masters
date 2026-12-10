# ==========================================================================
#  Stage 10.2 - experiment 1: searching the portal's own descriptions
# ==========================================================================
def stage10_search(ctx):
    """Build the index over every description, then race it against scanning the table."""
    n_docs = min(cap(50_000, floor=1_000), len(ctx["listings"]))
    ls_df = ctx["listings"].head(n_docs).reset_index(drop=True)
    texts = ls_df["description"].tolist()
    ids = ls_df["listing_id"].to_numpy()

    idx, t_build = timed(index_build, texts, ids)
    idf = tfidf_idf(idx)
    norms, t_norms = timed(tfidf_norms, idx, idf)
    info = index_info(idx)

    # ---- what the weights look like ------------------------------------------------------
    by_idf = sorted(idf.items(), key=lambda kv: kv[1])
    common = [(t, idx["df"][t]) for t, _ in by_idf[:4]]          # low idf -> little information
    rare = [(t, idx["df"][t]) for t, _ in by_idf[-4:][::-1]]     # high idf -> a real filter
    print(f"Stage 10: {n_docs:,} descriptions, {info['n_tokens']:,} tokens, "
          f"{info['terms']} distinct terms, {info['postings']:,} postings "
          f"({info['avg_postings']:.0f} per term). The index costs {human(info['bytes'])} "
          f"({info['bytes'] / len(texts):.0f} bytes per listing) and is built in {fmt_s(t_build)}, "
          f"the norm of every document vector in {fmt_s(t_norms)}.")
    print(f"          most common: " + ", ".join(f"{t} in {df / n_docs:.0%}" for t, df in common)
          + " -> idf " + ", ".join(f"{idf[t]:.2f}" for t, _ in common))
    print(f"          rarest: " + ", ".join(f"{t} in {df:,}" for t, df in rare)
          + " -> idf " + ", ".join(f"{idf[t]:.2f}" for t, _ in rare) + "\n")

    # ---- five queries: the index against a scan over precomputed bags, then against raw text
    queries = ["parking lift", "bright studio balcony", "gym pool security",
               "house garden playground", "metro school kindergarten"]
    bags, t_bags = timed(lambda ts: [Counter(tokenise(t)) for t in ts], texts)
    rows = []
    for q in queries:
        (hits, n_match), t_idx = median_time(index_query, idx, idf, norms, q, 5, repeat=3)
        (naive_hits, n_naive), t_naive = timed(naive_scan, bags, idf, norms, q, 5)
        assert n_match == n_naive, (q, n_match, n_naive)        # the index must return what a scan does
        assert [d for _, d in hits] == [d for _, d in naive_hits]   # ... in the same order
        rows.append({"query": q, "matches": n_match, "of documents": n_match / n_docs,
                     "index (µs)": t_idx * 1e6, "scan (µs)": t_naive * 1e6,
                     "speedup": t_naive / t_idx})
    qres = pd.DataFrame(rows).set_index("query")
    table(qres.assign(**{"of documents": qres["of documents"].map("{:.1%}".format),
                         "index (µs)": qres["index (µs)"].map("{:,.1f}".format),
                         "scan (µs)": qres["scan (µs)"].map("{:,.1f}".format),
                         "speedup": qres["speedup"].map("{:,.0f}x".format)}),
          index=True, caption="Stage 10: the same query answered by the index and by a scan "
                              "(identical matches and identical ranking, checked):")

    # ---- the answer a buyer would see ----------------------------------------------------
    best = index_query(idx, idf, norms, "parking lift balcony", 5)[0]
    shown = ls_df.iloc[[d for _, d in best]][["listing_id", "district", "type", "rooms", "area", "price"]]
    shown.insert(0, "rank", np.arange(1, len(shown) + 1))
    shown["score"] = [round(s, 3) for s, _ in best]
    shown["description"] = [texts[d][:52] + "..." for _, d in best]
    table(shown, index=False, caption="Stage 10: ranking for the query \"parking lift balcony\":")

    # ---- and what the worst case costs: no forward index at all --------------------------
    (_, n_raw), t_raw = timed(naive_scan_raw, texts, idf, norms, queries[0], 5)
    t_idx_one = qres.loc[queries[0], "index (µs)"] / 1e6
    print(f"Without any index a single query re-tokenises all {n_docs:,} descriptions and costs "
          f"{fmt_s(t_raw)} against {fmt_s(t_idx_one)} for the index - "
          f"{t_raw / t_idx_one:,.0f}x. Even with the bags precomputed ({fmt_s(t_bags)} to build) "
          f"the scan still costs {qres['scan (µs)'].median():,.0f} µs, because it visits every "
          f"document while the index visits only the postings of the query terms: the rarest term "
          f"of the first query has {idx['df'].get(queries[0].split()[0], 0):,} postings.\n")
    print(f"Scaling to the portal: 5 queries per second over {n_docs:,} descriptions costs "
          f"{fmt_s(5 * qres['scan (µs)'].median() * 1e-6)} of scanning per second against "
          f"{fmt_s(5 * qres['index (µs)'].median() * 1e-6)} of index lookups - and the index is "
          f"paid for once. The index does not shrink the data, it removes the documents that "
          f"cannot match; a search engine adds compression, sharding and caching on top of exactly "
          f"this structure.\n")

    record("10", "Inverted index + TF-IDF", f"rank {n_docs:,} descriptions",
           "build Θ(tokens), query Θ(postings of the query terms)",
           f"{fmt_s(t_build)} to build, {qres['index (µs)'].median():,.0f} µs per query vs "
           f"{qres['scan (µs)'].median():,.0f} µs to scan ({qres['speedup'].median():.0f}x)")
    return {"idx": idx, "idf": idf, "norms": norms, "info": info, "qres": qres, "t_build": t_build,
            "n_docs": n_docs, "queries": queries, "bags_time": t_bags, "raw_time": t_raw}
