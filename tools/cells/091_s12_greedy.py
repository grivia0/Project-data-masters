# ==========================================================================
#  Stage 12.1 - greedy and dynamic programming for scheduling and packing
# ==========================================================================
def interval_greedy(intervals, key="finish"):
    """Θ(n log n): take the appointment that ends first, then the next compatible one.

    `key="finish"` is the provably optimal rule for maximising the *count*; "start" and "arrival" (the input
    order) are the two plausible-looking alternatives the experiment measures against it."""
    if key == "finish":
        order = sorted(intervals, key=lambda x: (x[1], x[0]))
    elif key == "start":
        order = sorted(intervals, key=lambda x: (x[0], x[1]))
    else:
        # first come, first served: answer whoever asks first and simply refuse the ones that collide
        chosen, taken = [], []
        for s, e, _v, i in intervals:
            if all(e <= s2 or s >= e2 for s2, e2 in taken):
                chosen.append(i)
                taken.append((s, e))
        return chosen
    chosen, last_end = [], -float("inf")
    for s, e, v, i in order:
        if s >= last_end:                                    # starts when the previous one has finished
            chosen.append(i)
            last_end = e
    return chosen


def interval_value(chosen, intervals):
    """Total value of a set of chosen interval ids."""
    value = {i: v for _s, _e, v, i in intervals}
    return sum(value[i] for i in chosen)


def weighted_interval_dp(intervals):
    """Θ(n log n): OPT(j) = max(OPT(j−1), v_j + OPT(p(j))) over the intervals sorted by finish time.

    `p(j)` is the last interval that finishes before `j` starts, found by binary search instead of a scan -
    that is the Θ(n log n) instead of Θ(n²)."""
    order = sorted(intervals, key=lambda x: (x[1], x[0]))
    n = len(order)
    ends = [e for _s, e, _v, _i in order]
    prev = []
    for j, (s, _e, _v, _i) in enumerate(order):
        prev.append(bisect.bisect_right(ends, s) - 1)        # last interval ending at or before s
    best = [0.0] * (n + 1)
    for j in range(1, n + 1):
        take = order[j - 1][2] + (best[prev[j - 1] + 1] if prev[j - 1] >= 0 else 0.0)
        best[j] = max(best[j - 1], take)
    chosen, j = [], n
    while j > 0:                                             # walk the table backwards to recover the set
        if best[j] == best[j - 1]:
            j -= 1
        else:
            chosen.append(order[j - 1][3])
            j = prev[j - 1] + 1
    return {"value": best[n], "chosen": sorted(chosen)}


def knapsack_dp(items, capacity):
    """Θ(n·W) 0/1 knapsack: `items` are (weight, value). Pseudo-polynomial - linear in the capacity.

    The one-dimensional table is updated right to left so that each item is used at most once; updating it
    left to right would silently solve the *unbounded* knapsack instead."""
    W = int(capacity)
    best = [0.0] * (W + 1)
    take = [bytearray(W + 1) for _ in items]
    for k, (w, v) in enumerate(items):
        wi = int(w)
        if wi > W:
            continue
        for c in range(W, wi - 1, -1):
            cand = best[c - wi] + v
            if cand > best[c] + 1e-12:
                best[c] = cand
                take[k][c] = 1
    chosen, c = [], W
    for k in range(len(items) - 1, -1, -1):                  # undo the table to read the set back
        if take[k][c]:
            chosen.append(k)
            c -= int(items[k][0])
    return {"value": best[W], "chosen": sorted(chosen), "weight": sum(items[k][0] for k in chosen)}


def knapsack_greedy(items, capacity):
    """Θ(n log n): take items in decreasing value-per-kilo until the capacity is used up. No guarantee."""
    order = sorted(range(len(items)), key=lambda k: -(items[k][1] / max(items[k][0], 1e-9)))
    value, weight, chosen = 0.0, 0.0, []
    for k in order:
        if weight + items[k][0] <= capacity + 1e-9:
            value += items[k][1]
            weight += items[k][0]
            chosen.append(k)
    return {"value": value, "chosen": sorted(chosen), "weight": weight}


def knapsack_frac_bound(items, capacity):
    """The fractional (LP) optimum: the greedy ratio order, but the last item may be cut in half. An upper bound."""
    order = sorted(range(len(items)), key=lambda k: -(items[k][1] / max(items[k][0], 1e-9)))
    value, weight = 0.0, 0.0
    for k in order:
        w, v = items[k]
        if weight + w <= capacity:
            value += v
            weight += w
        else:
            value += v * (capacity - weight) / w
            break
    return value


def knapsack_brute(items, capacity):
    """Exhaustive search over all subsets - only for tiny instances, and only to check the DP."""
    best = 0.0
    for r in range(len(items) + 1):
        for combo in itertools.combinations(range(len(items)), r):
            w = sum(items[k][0] for k in combo)
            if w <= capacity + 1e-9:
                best = max(best, sum(items[k][1] for k in combo))
    return best
