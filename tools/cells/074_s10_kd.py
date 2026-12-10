# ==========================================================================
#  Stage 10.3 - the kd-tree: nearest listings to a point on the map
# ==========================================================================
# A kd-tree is a binary search tree in two dimensions: every node splits space by one axis at the
# median, so the tree is balanced by construction and a nearest-neighbour query only descends into
# the half that can still contain a closer point. Searching a rectangle needs a bounding box per
# node, otherwise the query has to walk both halves.
def kd_build(xy, idx=None, depth=0):
    """Median-split kd-tree over xy (n×2, [lat, lon]). Returns the root node or None."""
    idx = np.arange(len(xy)) if idx is None else idx
    if len(idx) == 0:
        return None
    axis = depth % 2
    order = idx[np.argsort(xy[idx, axis], kind="stable")]
    mid = len(order) // 2
    sub = xy[order]
    node = {"axis": axis, "point": xy[order[mid]], "id": int(order[mid]),
            "split": float(xy[order[mid], axis]), "n": len(order),
            "bbox": (float(sub[:, 0].min()), float(sub[:, 0].max()),
                     float(sub[:, 1].min()), float(sub[:, 1].max()))}
    node["left"] = kd_build(xy, order[:mid], depth + 1)
    node["right"] = kd_build(xy, order[mid + 1:], depth + 1)
    return node


def kd_knn(root, q, k=5):
    """The k nearest neighbours of q = (lat, lon). Returns ([(d², id), ...], nodes_visited)."""
    best, visited = [], [0]                    # best is a max-heap of (-d², id): the worst of the k

    def visit(nd):
        if nd is None:
            return
        visited[0] += 1
        p = nd["point"]
        d2 = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
        if len(best) < k:
            heapq.heappush(best, (-d2, nd["id"]))
        elif d2 < -best[0][0]:
            heapq.heapreplace(best, (-d2, nd["id"]))
        diff = q[nd["axis"]] - nd["split"]
        near, far = (nd["left"], nd["right"]) if diff <= 0 else (nd["right"], nd["left"])
        visit(near)                            # the half that contains q, always
        if len(best) < k or diff * diff < -best[0][0]:
            visit(far)                         # the other half only if it can still win

    visit(root)
    return sorted((-neg, i) for neg, i in best), visited[0]


def kd_range(root, box):
    """Every point inside box = (lat0, lat1, lon0, lon1); returns (ids, nodes_visited)."""
    lat0, lat1, lon0, lon1 = box
    out, visited, stack = [], 0, [root]
    while stack:
        nd = stack.pop()
        if nd is None:
            continue
        visited += 1
        b = nd["bbox"]                          # b = (lat_min, lat_max, lon_min, lon_max)
        if b[1] < lat0 or b[0] > lat1 or b[3] < lon0 or b[2] > lon1:
            continue                            # the whole subtree is outside the window
        p = nd["point"]
        if lat0 <= p[0] <= lat1 and lon0 <= p[1] <= lon1:
            out.append(nd["id"])
        stack.append(nd["left"])
        stack.append(nd["right"])
    return out, visited


def knn_brute(xy, q, k=5):
    """The baseline: squared distance to every point, then a partial sort."""
    d2 = (xy[:, 0] - q[0]) ** 2 + (xy[:, 1] - q[1]) ** 2
    return np.argsort(d2)[:k]


print("kd-tree ready: kd_build (median split, bounding boxes), kd_knn (pruned), kd_range, knn_brute")
