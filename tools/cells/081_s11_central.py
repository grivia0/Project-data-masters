# ==========================================================================
#  Stage 11.1 - centrality and PageRank, hand-written on the Stage 7 graph
# ==========================================================================
def centrality_degree(adj):
    """Θ(V): the neighbour count. Cheap, and the measure that flatters a node in the middle of a line."""
    return {u: len(nbrs) for u, nbrs in adj.items()}


def centrality_closeness(adj):
    """Θ(V·(V+E)): one BFS per node from Stage 7, C(u) = (reachable − 1) / Σ d(u,v).

    Unreachable nodes are left out of the denominator rather than counted as infinite distance, which is
    why the formula uses the number of nodes the BFS actually reached instead of len(adj)."""
    out = {}
    for u in adj:
        dist = bfs(adj, u)["dist"]
        total = sum(dist.values())
        out[u] = (len(dist) - 1) / total if total else 0.0
    return out


def centrality_betweenness(adj):
    """Θ(V·E) Brandes: one BFS per source, dependencies δ pushed back along the shortest-path DAG.

    The alternative - a shortest-path search between every pair - is Θ(V³) on a dense graph; on this one it
    would be Θ(V²·(V+E)), i.e. 80 × more BFS runs for the same answer."""
    between = {u: 0.0 for u in adj}
    for s in adj:
        order, dist, parents = [], {s: 0}, {s: []}
        sigma = {s: 1.0}                                   # number of shortest paths from s to u
        q = deque([s])
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                if v not in dist:                          # first time: v joins the BFS tree
                    dist[v] = dist[u] + 1
                    parents[v] = [u]
                    q.append(v)
                elif dist[v] == dist[u] + 1:               # another shortest path to an already-seen node
                    parents[v].append(u)
                if dist[v] == dist[u] + 1:
                    sigma[v] = sigma.get(v, 0.0) + sigma[u]
        delta = {u: 0.0 for u in adj}
        for u in reversed(order):                          # leaves first: every dependency is complete
            for p in parents.get(u, ()):
                delta[p] += sigma[p] / sigma[u] * (1.0 + delta[u])
            if u != s:
                between[u] += delta[u]
    return {u: b / 2.0 for u, b in between.items()}         # undirected: every pair was counted twice


def pagerank(adj, damping=0.85, iters=100, tol=1e-13, personal=None, fast=True):
    """Θ(iters · E) power iteration: r ← (1−d)·p + d·Pᵀr.

    The walk is weighted by travel *speed*, so a traveller prefers a metro link to a walking link; `fast`
    just selects 1/minutes as the weight. `personal` gives personalised PageRank (teleport mass in one node).
    Returns the vector, the number of iterations used, and the L1 residual of every iteration so convergence
    can be plotted instead of claimed."""
    nodes = list(adj)
    V = len(nodes)
    index = {u: i for i, u in enumerate(nodes)}
    P = np.zeros((V, V))
    for u, nbrs in adj.items():
        if not nbrs:
            continue
        w = np.array([(1.0 / t if fast else 1.0) for t in nbrs.values()], dtype=float)
        w /= w.sum()                                       # the walker picks a link ∝ its speed
        P[index[u], [index[v] for v in nbrs]] = w
    p = np.full(V, 1.0 / V) if personal is None else np.asarray(personal, dtype=float)
    p = p / p.sum()
    r, residuals = p.copy(), []
    for it in range(iters):
        r_next = (1.0 - damping) * p + damping * (P.T @ r)
        residuals.append(float(np.abs(r_next - r).sum()))
        r = r_next
        if residuals[-1] < tol:
            break
    return {"rank": {u: float(r[index[u]]) for u in nodes}, "iters": len(residuals),
            "residual": residuals, "vector": r, "nodes": nodes}


def rank_corr(a, b):
    """Spearman rank correlation of two score dictionaries - same node set, ties broken by average rank."""
    keys = list(a)
    ra = pd.Series([a[k] for k in keys]).rank()
    rb = pd.Series([b[k] for k in keys]).rank()
    return float(ra.corr(rb))


def mean_hop_distance(adj, subset):
    """Average hop distance over the ordered pairs of `subset` that are still connected - Θ(|S|·(V+E)).

    A node that has been removed from the graph (a closed station, a sealed district) is not looked up:
    every pair that needs it is counted as disconnected instead of raising a KeyError."""
    tot, n_pairs, unreachable = 0.0, 0, 0
    reach = {u: (bfs(adj, u)["dist"] if u in adj else {}) for u in subset}
    for u in subset:
        dist = reach[u]
        for v in subset:
            if v == u:
                continue
            if v in dist:
                tot += dist[v]
                n_pairs += 1
            else:
                unreachable += 1
    return tot / n_pairs if n_pairs else float("inf"), unreachable


def graph_without(adj, drop):
    """Copy of the adjacency dictionary with node `drop` removed from both sides of every edge."""
    return {u: {v: w for v, w in nbrs.items() if v != drop and u != drop}
            for u, nbrs in adj.items() if u != drop}
