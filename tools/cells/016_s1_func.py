def stage1(ctx):
    """Stage 1 as one function (used by final())."""
    return stage1_skiplist(stage1_amortised(stage1_lookup(ctx)))


print("stage1() is ready (lookup, amortised cost and skip list)")
