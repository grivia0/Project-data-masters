# ==========================================================================
#  Stage 7.2 - the eight hand-written graph algorithms (no library, no classes)
# ==========================================================================
def bfs(adj, src):
    """Θ(V+E): hops from src with a FIFO queue. BFS *is* Dijkstra when every weight equals 1."""
    dist, parent, order = {src: 0}, {src: None}, []
    q = deque([src])
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return {"dist": dist, "parent": parent, "order": order}


def dfs_stack(adj, src):
    """Θ(V+E) with an explicit stack - the preorder visit list and the DFS tree."""
    dist, parent, order = {src: 0}, {src: None}, []
    stack = [src]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                parent[v] = u
                stack.append(v)
    return {"dist": dist, "parent": parent, "order": order}


def dfs_rec(adj, src):
    """The same traversal written recursively - same Θ(V+E), but the depth is the graph's depth."""
    dist, parent, order = {}, {}, []

    def go(u, depth):
        dist[u] = depth
        order.append(u)
        for v in adj[u]:
            if v not in dist:
                parent[v] = u
                go(v, depth + 1)

    parent[src] = None
    go(src, 0)
    return {"dist": dist, "parent": parent, "order": order}


def dag_back_edge(adj):
    """Colour DFS (white / grey / black) on a directed graph: an edge to a grey node closes a cycle."""
    color = {u: 0 for u in adj}
    for s in adj:
        if color[s]:
            continue
        color[s] = 1
        stack = [(s, iter(adj[s]))]
        while stack:
            u, it = stack[-1]
            for v in it:
                if color.get(v, 2) == 1:            # grey: still on the stack -> back edge
                    return (u, v)
                if color.get(v, 2) == 0:
                    color[v] = 1
                    stack.append((v, iter(adj.get(v, {}))))
                    break
            else:
                color[u] = 2                        # black: finished, all descendants done
                stack.pop()
    return None


def dijkstra(adj, sources, target=None):
    """Θ((V+E) log V) with the Stage 5 heap. `sources` is one node or a *list* of nodes (multi-source).

    Settling a node once is correct only because every weight is ≥ 0: no later path can be shorter.
    Only a list/set counts as several sources, so a tuple stays a single node - the lattices below use
    (row, column) tuples as node names."""
    sources = list(sources) if isinstance(sources, (list, set)) else [sources]
    dist = {s: 0.0 for s in sources}
    parent = {s: None for s in sources}
    heap = heap_build([(0.0, s) for s in sources])       # Floyd's Θ(k) build, reused from Stage 5
    settled = set()
    while heap:
        d, u = heap_pop(heap)
        if u in settled:
            continue
        settled.add(u)
        if target is not None and u == target:
            break
        for v, w in adj[u].items():
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = u
                heap_push(heap, (nd, v))
    return {"dist": dist, "parent": parent, "settled": settled, "n_settled": len(settled)}


def dijkstra_scan(adj, sources):
    """The same algorithm with a Θ(V) linear scan for the minimum instead of the heap: Θ(V²)."""
    sources = list(sources) if isinstance(sources, (list, set)) else [sources]
    dist = {u: math.inf for u in adj}
    for s in sources:
        dist[s] = 0.0
    settled = set()
    while len(settled) < len(adj):
        best, u = math.inf, None
        for v, dv in dist.items():                      # the Θ(V) scan: find the closest node
            if v not in settled and dv < best:
                best, u = dv, v
        if u is None:
            break
        settled.add(u)
        for v, w in adj[u].items():
            if v not in settled and best + w < dist[v]:
                dist[v] = best + w
    return {"dist": dist, "settled": settled, "n_settled": len(settled)}


def bellman_ford(adj, src):
    """Θ(V·E): relax every edge V-1 times. No heap, no ordering assumption, negative weights allowed."""
    dist = {u: math.inf for u in adj}
    parent = {u: None for u in adj}
    dist[src] = 0.0
    edges = [(u, v, w) for u, nbrs in adj.items() for v, w in nbrs.items()]
    relaxations = 0
    for _ in range(len(adj) - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                parent[v] = u
                changed = True
                relaxations += 1
        if not changed:                                 # converged early: nothing left to relax
            break
    return {"dist": dist, "parent": parent, "relaxations": relaxations}


def bellman_ford_sync(adj, src):
    """The textbook form: each pass relaxes every edge against the *previous* pass's distances.

    That copy is what makes the Θ(V·E) bound tight - the wave can only advance one edge per pass, so a
    graph of diameter d needs d passes whatever order the edges are stored in."""
    nodes = list(adj)
    dist = {u: math.inf for u in nodes}
    dist[src] = 0.0
    edges = [(u, v, w) for u, nbrs in adj.items() for v, w in nbrs.items()]
    passes, relaxations = 0, 0
    for _ in range(len(nodes) - 1):
        passes += 1
        new, changed = dict(dist), False
        for u, v, w in edges:
            if dist[u] + w < new[v] - 1e-12:
                new[v] = dist[u] + w
                changed = True
                relaxations += 1
        dist = new
        if not changed:                                 # a pass with no improvement: it has converged
            passes -= 1
            break
    return {"dist": dist, "passes": passes, "relaxations": relaxations}


def astar(adj, xy, src, target, speed_kmh=MAX_KMH, h=None):
    """Dijkstra with the key f = g+h, where h is a lower bound on the remaining cost.

    By default h is the straight-line time at the fastest speed in the city: nothing moves faster than
    `speed_kmh`, so h never overestimates and the first time the target is settled its distance is
    optimal. With h ≡ 0 the settled set is exactly Dijkstra's. Ties on f are broken towards the larger
    g - the deeper node - because a tie with a small g is a node we barely know anything about yet."""
    if h is None:
        tlat, tlon = xy[target]
        h = lambda v: minutes(hav_km(xy[v][0], xy[v][1], tlat, tlon), speed_kmh)   # noqa: E731
    dist, parent = {src: 0.0}, {src: None}
    heap = [(h(src), -0.0, src)]
    settled = set()
    while heap:
        f, neg_g, u = heap_pop(heap)
        if u in settled:
            continue
        settled.add(u)
        if u == target:
            break
        g = -neg_g
        for v, w in adj[u].items():
            ng = g + w
            if ng < dist.get(v, math.inf):
                dist[v] = ng
                parent[v] = u
                heap_push(heap, (ng + h(v), -ng, v))
    return {"dist": dist, "parent": parent, "settled": settled, "n_settled": len(settled)}


def prim(adj):
    """Minimum spanning tree with the same heap: the queue key is the cheapest edge into the tree."""
    start = next(iter(adj))
    in_tree = {start}
    tree, total = [], 0.0
    heap = [(w, start, v) for v, w in adj[start].items()]
    heap_build(heap)
    while heap and len(in_tree) < len(adj):
        w, u, v = heap_pop(heap)
        if v in in_tree:
            continue
        in_tree.add(v)
        tree.append((u, v, w))
        total += w
        for x, wx in adj[v].items():
            if x not in in_tree:
                heap_push(heap, (wx, v, x))
    return {"edges": tree, "total": total, "n": len(in_tree)}


def kahn(dag):
    """Θ(V+E): in-degree + a queue of ready nodes. Returns None if the graph has a cycle."""
    indeg = {u: 0 for u in dag}
    for u, nbrs in dag.items():
        for v in nbrs:
            indeg[v] = indeg.get(v, 0) + 1
    q = deque([u for u in dag if indeg[u] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in dag[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == len(dag) else None


def kahn_scan(dag):
    """The same order without the queue: rescan all nodes for in-degree 0 every round - Θ(V²)."""
    indeg = {u: 0 for u in dag}
    for u, nbrs in dag.items():
        for v in nbrs:
            indeg[v] = indeg.get(v, 0) + 1
    done, order = set(), []
    while len(order) < len(dag):
        pick = None
        for u in dag:                                   # the Θ(V) scan, repeated V times
            if u not in done and indeg[u] == 0:
                pick = u
                break
        if pick is None:
            return None
        done.add(pick)
        order.append(pick)
        for v in dag[pick]:
            indeg[v] -= 1
    return order


def topo_valid(dag, order):
    """Every edge must point forward in a topological order - the definition, checked directly."""
    pos = {u: i for i, u in enumerate(order)}
    return all(pos[u] < pos[v] for u, nbrs in dag.items() for v in nbrs)


def path_of(parent, src, dst):
    """Walk the parent pointers back from dst - how a route is actually reported to the user."""
    out, u = [], dst
    while u is not None and u != src:
        out.append(u)
        u = parent.get(u)
    return [src] + out[::-1] if u == src or src == dst else []


def complete_graph(n, seed=SEED):
    """K_n with random weights in [1, 10): E = n(n-1)/2, i.e. as dense as a graph can be."""
    rng = np.random.default_rng(seed + 72)
    adj = {i: {} for i in range(n)}
    for u in range(n):
        for v in range(u + 1, n):
            w = float(rng.uniform(1.0, 10.0))
            adj[u][v] = w
            adj[v][u] = w
    return adj


def grid_graph(side):
    """A side×side square lattice (E ≈ 2V, all weights 1) - the scaling test bed for BFS/DFS/Dijkstra."""
    adj = {(r, c): {} for r in range(side) for c in range(side)}
    for (r, c), nbrs in adj.items():
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if (rr, cc) in adj:
                nbrs[(rr, cc)] = 1.0
    return adj


def dag_random(n, m, seed=SEED):
    """A random DAG: edges only ever go from a lower index to a higher one, so it cannot have a cycle."""
    rng = np.random.default_rng(seed + 71)
    dag = {i: {} for i in range(n)}
    for _ in range(m):
        a, b = sorted(rng.integers(0, n, 2).tolist())
        if a != b:
            dag[a][b] = 1.0
    return dag


print("graph algorithms ready:", ", ".join(["bfs", "dfs_stack", "dfs_rec", "dag_back_edge", "dijkstra",
                                            "dijkstra_scan", "bellman_ford", "bellman_ford_sync", "astar",
                                            "prim", "kahn", "kahn_scan"]))
