def stage6(ctx):
    """Stage 6: seven hand-written sorts - correctness, comparison counts, timing, recursion depth."""
    counts = stage6_counts(ctx)
    bench = stage6_bench(ctx)
    depth = stage6_depth(ctx)
    stage6_plot(bench, depth)
    ctx["sorting"] = {"counts": counts, "bench": bench, "depth": depth}
    return ctx


ctx = stage6(ctx)