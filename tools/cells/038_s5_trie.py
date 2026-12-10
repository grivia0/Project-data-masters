# ==========================================================================
#  Stage 5.3 - Trie: autocomplete for street and residential-complex names
# ==========================================================================
# A node is a plain dict {char: child}; the end-of-word marker is the "" key, whose value is the
# frequency (the number of listings at that street), so "top-3 suggestions" is a top-k over a subtree.
def trie_new():
    return {"root": {}, "nodes": 1, "words": 0}


def trie_add(t, word, freq=1):
    """Θ(len(word)): follow or create one node per character, then bump the word counter."""
    node = t["root"]
    for ch in word:
        nxt = node.get(ch)
        if nxt is None:
            nxt = {}
            node[ch] = nxt
            t["nodes"] += 1
        node = nxt
    if "" not in node:
        t["words"] += 1
    node[""] = node.get("", 0) + freq
    return t


def trie_build(entries):
    """Build from an iterable of (word, freq) or plain words."""
    t = trie_new()
    for item in entries:
        if isinstance(item, tuple):
            trie_add(t, item[0], item[1])
        else:
            trie_add(t, item)
    return t


def trie_freq(t, word):
    """Exact lookup: Θ(len(word)), and no comparison with any other word."""
    node = t["root"]
    for ch in word:
        node = node.get(ch)
        if node is None:
            return 0
    return node.get("", 0)


def trie_below(t, prefix):
    """Walk Θ(len(prefix)) nodes, then enumerate every word stored below them."""
    node = t["root"]
    for ch in prefix:
        node = node.get(ch)
        if node is None:
            return []
    out, stack = [], [(node, prefix)]
    while stack:
        cur, path = stack.pop()
        if "" in cur:
            out.append((cur[""], path))
        for ch, nxt in cur.items():
            if ch:
                stack.append((nxt, path + ch))
    return out


def trie_suggest(t, prefix, k=5):
    """The k most popular completions: a heap of size k over the subtree (Stage 5.1 reused)."""
    found = trie_below(t, prefix)
    if len(found) <= k:
        return sorted(found, reverse=True)
    top, _ = topk_stream(found, k)
    return sorted(top, reverse=True)


def array_suggest(words_sorted, freq, prefix, k=5):
    """The same answer from a sorted array: bisect to the range start, scan it, keep the top k."""
    i = bisect.bisect_left(words_sorted, prefix)
    hits = []
    while i < len(words_sorted) and words_sorted[i].startswith(prefix):
        hits.append((freq[words_sorted[i]], words_sorted[i]))
        i += 1
    return heapq.nlargest(k, hits)


# ==========================================================================
#  Stage 5.3 - the experiment: suggestions, and where the trie actually wins
# ==========================================================================
def stage5_trie(ctx):
    listings = ctx["listings"]
    rng = np.random.default_rng(SEED + 53)

    # ---- the dictionary: every street and every complex, with the number of listings behind it ----
    counts = {}
    for col in ("street", "complex"):
        vc = listings.loc[listings[col].ne(""), col].value_counts()
        for w, c in vc.items():
            counts[str(w)] = counts.get(str(w), 0) + int(c)
    words = sorted(counts)
    trie = trie_build((w, counts[w]) for w in words)
    chars = sum(len(w) for w in words)
    print(f"dictionary: {len(words):,} names, {chars:,} characters -> a trie of {trie['nodes']:,} nodes "
          f"({chars / trie['nodes']:.2f} characters per node: the prefixes are shared), "
          f"{human(size_of(trie))} of memory against {human(size_of(words) + size_of(counts))} "
          f"for the list + dict")

    # ---- what the user sees while typing ----
    print("autocomplete (top 3 by number of listings):")
    for prefix in ("Ch", "Yun", "Sky", "Nav", "Bo"):
        got = trie_suggest(trie, prefix, 3)
        if got:
            print(f"  {prefix!r:8} -> " + "; ".join(f"{w} ({c:,})" for c, w in got))

    # ---- correctness and speed against the sorted array ----
    probes = []
    for _ in range(500):
        w = words[int(rng.integers(0, len(words)))]
        probes.append(w[: int(rng.integers(1, len(w) + 1))])
    ok = all(trie_suggest(trie, p, 5) == array_suggest(words, counts, p, 5) for p in probes)
    _, t_trie = timed(lambda: [trie_suggest(trie, p, 5) for p in probes], repeat=3)
    _, t_arr = timed(lambda: [array_suggest(words, counts, p, 5) for p in probes], repeat=2)
    print(f"\n{len(probes):,} prefixes, identical top-5 from both: {ok}; trie {fmt_s(t_trie / len(probes))} "
          f"per query, sorted array + bisect {fmt_s(t_arr / len(probes))}")
    winner = "the C bisect" if t_arr < t_trie or t_arr == t_trie else "the trie"
    print(f"  at {len(words):,} names {winner} wins; the trie replaces Θ(log n) comparisons with "
          f"Θ(L) dictionary hops, which pays off for long prefixes and a dictionary that changes\n")
    record("5", "Trie (prefix tree)", f"{len(words):,} names, {len(probes):,} prefixes",
           "Θ(L) prefix walk + subtree vs Θ(log n + k) bisect",
           f"{fmt_s(t_trie / len(probes))} vs {fmt_s(t_arr / len(probes))} per autocomplete query")

    # ---- scaling on a synthetic dictionary that shares prefixes, like real street names do ----
    base = np.array(words, dtype=object)

    def synth(m):
        pick = base[rng.integers(0, len(base), m)]
        return [f"{b} {i}" for i, b in enumerate(pick)]

    sizes = [m for m in (1_000, 5_000, 20_000) if m > len(words)] or [len(words)]
    rows = []
    for m in sizes:
        names = synth(m)
        t_m, t_build = timed(trie_build, names)
        arr, t_sort = timed(sorted, names)
        freq_m = dict.fromkeys(names, 1)
        exact = names[:200]
        prefs = [n[:-1] for n in names[:200]]
        answers = float(np.mean([len(trie_below(t_m, p)) for p in prefs]))
        _, tl_t = timed(lambda: [trie_freq(t_m, w) for w in exact], repeat=2)
        _, tl_a = timed(lambda: [bisect.bisect_left(arr, w) for w in exact], repeat=2)
        _, tc_t = timed(lambda: [trie_suggest(t_m, p, 5) for p in prefs], repeat=2)
        _, tc_a = timed(lambda: [array_suggest(arr, freq_m, p, 5) for p in prefs], repeat=2)
        fresh = synth(200)
        _, ti_t = timed(lambda: [trie_add(t_m, w) for w in fresh])
        arr2 = list(arr)
        _, ti_a = timed(lambda: [bisect.insort(arr2, w) for w in fresh])
        rows.append({"names": m, "trie nodes": t_m["nodes"],
                     "build trie (ms)": t_build * 1e3,
                     "lookup trie (µs)": tl_t / len(exact) * 1e6,
                     "lookup bisect (µs)": tl_a / len(exact) * 1e6,
                     "complete trie (µs)": tc_t / len(prefs) * 1e6,
                     "complete bisect (µs)": tc_a / len(prefs) * 1e6,
                     "answers per prefix": answers,
                     "insert trie (µs)": ti_t / len(fresh) * 1e6,
                     "insert insort (µs)": ti_a / len(fresh) * 1e6})
    sdf = pd.DataFrame(rows).set_index("names")
    table(sdf.round(3), index=True,
          caption="Stage 5: a trie against a sorted array + bisect, on dictionaries of growing size:")
    print(f"nodes follow the characters inserted, not the words: "
          f"{sdf['trie nodes'].iloc[-1] / sdf.index[-1]:.1f} nodes per name at {sdf.index[-1]:,} "
          f"names - the shared prefixes are paid for once")
    print(f"exact lookup: trie {sdf['lookup trie (µs)'].iloc[0]:.2f} → "
          f"{sdf['lookup trie (µs)'].iloc[-1]:.2f} µs (Θ(L), it never looks at another word) against "
          f"bisect {sdf['lookup bisect (µs)'].iloc[0]:.2f} → {sdf['lookup bisect (µs)'].iloc[-1]:.2f} µs "
          f"(Θ(log n), and C-level comparisons are cheap)")
    print(f"autocomplete: trie {sdf['complete trie (µs)'].iloc[0]:.2f} → "
          f"{sdf['complete trie (µs)'].iloc[-1]:.2f} µs, bisect {sdf['complete bisect (µs)'].iloc[0]:.2f} → "
          f"{sdf['complete bisect (µs)'].iloc[-1]:.2f} µs - but the answer set grows from "
          f"{sdf['answers per prefix'].iloc[0]:.0f} to {sdf['answers per prefix'].iloc[-1]:.0f} words, so "
          f"both are paying for the answers, not for the dictionary")
    print(f"insert: trie {sdf['insert trie (µs)'].iloc[0]:.2f} → {sdf['insert trie (µs)'].iloc[-1]:.2f} µs "
          f"(the length of the word, nothing else) against insort "
          f"{sdf['insert insort (µs)'].iloc[0]:.2f} → {sdf['insert insort (µs)'].iloc[-1]:.2f} µs - the "
          f"memmove grows with n, and that is why a dictionary that changes all day wants a trie\n")
    record("5", "Trie scaling", f"up to {sizes[-1]:,} names", "Θ(L) insert vs Θ(n) insort",
           f"insert {sdf['insert trie (µs)'].iloc[-1]:.2f} µs vs {sdf['insert insort (µs)'].iloc[-1]:.2f} µs, "
           f"{sdf['trie nodes'].iloc[-1] / sdf.index[-1]:.1f} nodes per name")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].loglog(sdf.index, sdf["lookup trie (µs)"], "o-", label="trie: Θ(L) dictionary hops")
    ax[0].loglog(sdf.index, sdf["lookup bisect (µs)"], "s-", label="sorted array + bisect Θ(log n)")
    ax[0].set_xlabel("dictionary size, names"); ax[0].set_ylabel("time per exact lookup, µs")
    ax[0].set_title("lookup: independent of n vs logarithmic in n"); ax[0].legend(fontsize=8)
    ax[1].loglog(sdf.index, sdf["insert trie (µs)"], "o-", label="trie insert Θ(L)")
    ax[1].loglog(sdf.index, sdf["insert insort (µs)"], "s-", label="sorted list + insort Θ(n)")
    ax[1].set_xlabel("dictionary size, names"); ax[1].set_ylabel("time per inserted name, µs")
    ax[1].set_title("insertions: the memmove grows, the trie does not"); ax[1].legend(fontsize=8)
    save_plot(fig, "stage5_trie.png")
    return {"trie": trie, "words": words, "counts": counts, "scale": sdf,
            "per_query": t_trie / len(probes), "nodes": trie["nodes"]}

