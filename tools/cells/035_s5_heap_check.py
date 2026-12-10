# ==========================================================================
#  Stage 5.1 - the array IS the tree: a small heap drawn level by level, and a correctness check
# ==========================================================================
def stage5_check(ctx):
    """Insert 7 keys one by one, print the tree, then verify the implementation on random data."""
    h = []
    for key in (42, 17, 8, 99, 3, 55, 21):
        heap_push(h, key)
    print(f"array: {h}")
    print("levels: " + "  |  ".join(" ".join(f"{x:>3}" for x in lvl) for lvl in heap_levels(h)))
    print(f"parent of index 6 = (6-1)//2 = {heap_parent(6)}, children of index 2 = {heap_children(2)}; "
          f"height = {len(h).bit_length() - 1} = ⌊log₂ 7⌋ = 2, root = {heap_peek(h)} (the minimum)")
    print("pop order: " + ", ".join(str(heap_pop(h)) for _ in range(7)) + " - sorted, but only in that order\n")

    rng = np.random.default_rng(11)
    data = rng.integers(0, 10 ** 6, size=5_000).tolist()
    h = heap_build(data)
    ok_heap = heap_valid(h)
    out = heapsort(data)
    ok_sort = out == sorted(data)
    top, _ = topk_stream(data, 10)
    ok_top = sorted(top, reverse=True) == sorted(data, reverse=True)[:10]
    print(f"verification on 5 000 random keys: invariant {ok_heap}, heapsort == sorted() {ok_sort}, "
          f"top-10 correct {ok_top}")
    return {"ok": ok_heap and ok_sort and ok_top}