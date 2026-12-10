def stage5(ctx):
    """Stage 5: the heap (demo, checks, applications, benchmark) and the three composite structures."""
    info = stage5_check(ctx)
    ctx = stage5_apps(ctx)
    bench, kdf = stage5_bench(ctx)
    lru = stage5_lru(ctx)
    trie = stage5_trie(ctx)
    ipq = stage5_ipq(ctx)
    ctx["heap"] = {"ok": info["ok"], "bench": bench, "topk": kdf}
    ctx["lru"] = lru
    ctx["trie"] = {k: v for k, v in trie.items() if k != "trie"}
    ctx["ipq"] = ipq
    return ctx


ctx = stage5(ctx)
