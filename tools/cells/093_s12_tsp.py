# ==========================================================================
#  Stage 12.3 - the broker's tour: two heuristics, one exact DP, one lower bound
# ==========================================================================
def route_matrix(xy):
    """Θ(k²) haversine matrix between the stops (xy is k×2 of [lat, lon]); the diagonal is zero."""
    k = len(xy)
    D = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            D[i, j] = D[j, i] = hav_km(xy[i, 0], xy[i, 1], xy[j, 0], xy[j, 1])
    return D


def tour_length(D, tour):
    """Length of a closed tour given as a node order."""
    return float(sum(D[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def nearest_neighbour(D, start=0):
    """Θ(k²): always go to the closest unvisited stop. Greedy, and typically 20-35 % above optimal."""
    k = len(D)
    seen, tour = {start}, [start]
    while len(tour) < k:
        nxt = min((j for j in range(k) if j not in seen), key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        seen.add(nxt)
    return tour


def two_opt(D, tour, max_sweeps=200):
    """Θ(k²) per sweep: reverse a segment whenever that shortens the tour; stop when a sweep changes nothing.

    The 2-opt move is exactly the exchange argument of the greedy scheduling section, applied to edges -
    and unlike interval scheduling it carries no guarantee, which is why the exact DP below is needed."""
    tour = list(tour)
    k = len(tour)
    sweeps = 0
    improved = True
    while improved and sweeps < max_sweeps:
        improved = False
        sweeps += 1
        for i in range(k - 1):
            for j in range(i + 2, k if i else k - 1):
                a, b = tour[i], tour[i + 1]                    # re-read: a previous move may have reversed them
                c, d = tour[j], tour[(j + 1) % k]
                if D[a, b] + D[c, d] > D[a, c] + D[b, d] + 1e-12:
                    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                    improved = True
    return {"tour": tour, "length": tour_length(D, tour), "sweeps": sweeps}


def held_karp(D):
    """Θ(k²2ᵏ) exact TSP by DP over subsets. k ≤ 15 in practice: 2^15·15² ≈ 7 M transitions.

    `dp[mask, j]` is the cheapest path from 0 that visits exactly `mask` and ends at `j`; the tour closes by
    adding the edge back to 0. This is the only way to know how good the heuristics actually are."""
    k = len(D)
    full = 1 << k
    dp = np.full((full, k), np.inf)
    dp[1, 0] = 0.0
    for mask in range(full):
        row = dp[mask]
        if not np.isfinite(row).any():
            continue
        for j in range(k):
            if not (mask >> j) & 1 or not np.isfinite(row[j]):
                continue
            base = row[j]
            for m in range(1, k):
                if (mask >> m) & 1:
                    continue
                nm = mask | (1 << m)
                cand = base + D[j, m]
                if cand < dp[nm, m]:
                    dp[nm, m] = cand
    last = min(range(1, k), key=lambda j: dp[full - 1, j] + D[j, 0])
    best = float(dp[full - 1, last] + D[last, 0])
    order, mask, j = [], full - 1, last
    while j != 0:                                            # walk the DP backwards to recover the tour
        order.append(j)
        prev = int(np.argmin([dp[mask ^ (1 << j), i] + D[i, j] if (mask >> i) & 1 else np.inf
                              for i in range(k)]))
        mask, j = mask ^ (1 << j), prev
    return {"length": best, "tour": [0] + order[::-1]}


def mst_lower_bound(D):
    """Prim on the distance matrix: Θ(k²). TSP ≥ MST, so this turns any tour into a provable statement."""
    k = len(D)
    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    best = D[0].copy()
    best[0] = np.inf
    total = 0.0
    for _ in range(k - 1):
        j = int(np.argmin(np.where(in_tree, np.inf, best)))
        total += best[j]
        in_tree[j] = True
        best = np.minimum(best, D[j])
    return float(total)


def one_tree_bound(D):
    """Held–Karp's 1-tree bound: MST over the stops without node 0, plus its two cheapest edges.

    A tour is a 1-tree that also happens to be a cycle, so every 1-tree is no longer than the optimal tour -
    which makes this a lower bound. It is much tighter than the plain MST, and it is the bound a real solver
    runs subgradient steps on."""
    k = len(D)
    if k < 4:
        return mst_lower_bound(D)
    rest = D[1:, 1:]
    edges = np.array([D[0, j] for j in range(1, k)])
    two = float(np.sum(np.sort(edges)[:2]))
    return mst_lower_bound(rest) + two
