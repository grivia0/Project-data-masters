# ==========================================================================
#  Stage 11.2 - communities: label propagation, modularity, purity
# ==========================================================================
def label_propagation(adj, order=None, iters=100):
    """Θ(iters · E): every node adopts the most frequent label among its neighbours, in place.

    Labels start unique, so the number of communities is discovered rather than given. `order` fixes the
    visit sequence - the result depends on it, which is the honest reason to run the algorithm several times
    instead of once. Ties go to the label that is alphabetically first, so the run is deterministic."""
    labels = {u: u for u in adj}
    seq = sorted(adj) if order is None else list(order)
    changed, rounds = True, 0
    while changed and rounds < iters:
        changed = False
        rounds += 1
        for u in seq:
            if not adj[u]:
                continue
            tally = Counter(labels[v] for v in adj[u])
            top = max(tally.values())
            best = min(lab for lab, c in tally.items() if c == top)   # ties: the smallest label wins
            if tally[labels[u]] < top:                     # only move to a *strictly* more popular label
                labels[u] = best
                changed = True
    groups = defaultdict(list)
    for u, lab in labels.items():
        groups[lab].append(u)
    return {"labels": labels, "groups": dict(groups), "sizes": sorted((len(g) for g in groups.values()),
                                                                     reverse=True), "iters": rounds}


def modularity(adj, labels):
    """Q = Σ_c [ L_c/m − (d_c/2m)² ]. The expected-inside-edges term is what makes Q comparable across graphs."""
    m = sum(len(nbrs) for nbrs in adj.values()) / 2.0
    if m == 0:
        return 0.0
    inside = defaultdict(float)
    degree = defaultdict(float)
    for u, nbrs in adj.items():
        degree[labels[u]] += len(nbrs)
        for v in nbrs:
            if labels[u] == labels[v] and u <= v:          # count each inside edge once
                inside[labels[u]] += 1.0
    return sum(inside[c] / m - (degree[c] / (2 * m)) ** 2 for c in degree)


def partition_purity(labels, truth):
    """Share of nodes whose community is mostly made of their true class - the weighted majority per group."""
    groups = defaultdict(list)
    for u, lab in labels.items():
        groups[lab].append(truth[u])
    hits = sum(Counter(g).most_common(1)[0][1] for g in groups.values())
    return hits / len(labels)


def nmi(a, b):
    """Normalised mutual information of two partitions, in [0, 1] - 1 means the partitions are identical.

    Unlike purity it does not reward a partition that puts everything in one community, which is exactly the
    degenerate answer label propagation drifts to on a well-connected graph."""
    keys = list(a)
    n = len(keys)
    joint = Counter((a[k], b[k]) for k in keys)
    ca, cb = Counter(a[k] for k in keys), Counter(b[k] for k in keys)
    mi = 0.0
    for (x, y), nxy in joint.items():
        mi += nxy / n * math.log((nxy / n) / ((ca[x] / n) * (cb[y] / n)))
    ha = -sum(c / n * math.log(c / n) for c in ca.values())
    hb = -sum(c / n * math.log(c / n) for c in cb.values())
    return mi / math.sqrt(ha * hb) if ha > 0 and hb > 0 else 0.0
