# ==========================================================================
#  Stage 11.3 - max flow (Edmonds-Karp), min cut, and bipartite matching
# ==========================================================================
def flow_network(edges):
    """Capacities as {(u, v): c} with a zero reverse arc for every forward arc, both directions by default."""
    cap = defaultdict(float)
    for u, v, c in edges:
        cap[(u, v)] += float(c)
        cap.setdefault((v, u), 0.0)
    return cap


def max_flow(cap, src, sink):
    """Θ(V·E²) Edmonds-Karp: BFS finds the *shortest* augmenting path in the residual network.

    Ford-Fulkerson without the shortest-path rule can loop forever on irrational capacities; with it the
    number of augmentations is bounded by V·E/2, so the complexity is a guarantee and not a hope."""
    residual = defaultdict(float, {k: v for k, v in cap.items()})
    for (u, v) in list(cap):
        residual.setdefault((v, u), 0.0)
    nbr = defaultdict(set)                                  # residual adjacency, so a BFS scans E arcs, not V·E
    for (a, b) in residual:
        nbr[a].add(b)
    value, augments, paths = 0.0, 0, []
    while True:
        parent = {src: None}                                # BFS over arcs that still have capacity
        q = deque([src])
        while q and sink not in parent:
            u = q.popleft()
            for b in nbr[u]:
                if residual[(u, b)] > 1e-12 and b not in parent:
                    parent[b] = (u, residual[(u, b)])
                    q.append(b)
        if sink not in parent:
            break                                           # no augmenting path -> the flow is maximal
        bottleneck, node = float("inf"), sink
        while parent[node] is not None:
            bottleneck = min(bottleneck, parent[node][1])
            node = parent[node][0]
        node = sink
        while parent[node] is not None:
            prev = parent[node][0]
            residual[(prev, node)] -= bottleneck
            residual[(node, prev)] += bottleneck
            node = prev
        value += bottleneck
        augments += 1
        paths.append(bottleneck)
    return {"value": value, "augments": augments, "residual": residual, "paths": paths}


def min_cut(cap, flow, src):
    """The sink side of the cut: arcs (u, v) with u reachable from src in the residual graph and v not.

    Max-flow/min-cut guarantees this set sums to exactly the flow value - the assertion at the call site is
    the theorem, checked on the data."""
    residual = flow["residual"]
    seen, q = {src}, deque([src])
    while q:
        u = q.popleft()
        for (a, b), c in residual.items():
            if a == u and c > 1e-12 and b not in seen:
                seen.add(b)
                q.append(b)
    cut = [(u, v, cap[(u, v)]) for (u, v) in cap if cap[(u, v)] > 0 and u in seen and v not in seen]
    return {"side": seen, "edges": sorted(cut, key=lambda e: -e[2]),
            "capacity": sum(e[2] for e in cut)}


def bip_match(left, right, edges):
    """Θ(L·E) Kuhn: grow a matching, and when a buyer has no free flat, re-route an alternating path.

    `edges` is {left_node: [right_node, ...]}. Returns the matching and how many left nodes stayed unmatched."""
    adj = defaultdict(list)
    for u, vs in edges.items():
        adj[u] = list(vs)
    owner = {}                                             # right node -> left node holding it
    attempts = 0

    def try_assign(u, visited):
        nonlocal attempts
        for v in adj[u]:
            if v in visited:
                continue
            visited.add(v)
            attempts += 1
            if v not in owner or try_assign(owner[v], visited):
                owner[v] = u                                # free, or the current holder moved elsewhere
                return True
        return False

    matched = 0
    for u in left:
        if try_assign(u, set()):
            matched += 1
    return {"size": matched, "owner": owner, "unmatched": len(left) - matched, "steps": attempts}


def bip_greedy(left, right, edges):
    """The obvious alternative: walk the buyers in the given order and give each one any free flat (Θ(E))."""
    taken, size = set(), 0
    for u in left:
        for v in edges.get(u, ()):
            if v not in taken:
                taken.add(v)
                size += 1
                break
    return size
