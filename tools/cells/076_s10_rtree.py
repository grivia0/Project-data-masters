# ==========================================================================
#  Stage 10.4 - the R-tree: "show me everything in this map window"
# ==========================================================================
# A kd-tree answers "nearest to a point". A map asks a different question - "every listing inside
# this rectangle" - and it asks it at every zoom level. An R-tree groups nearby objects under a
# minimum bounding rectangle (MBR) and builds a tree of those rectangles, so a window query can
# throw away whole subtrees whose MBR does not intersect the window. Every spatial database
# (PostGIS, MongoDB, SQLite's R*Tree) is a descendant of this structure.
def bbox_union(a, b):
    """Smallest rectangle containing both."""
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def bbox_area(b):
    """Area of a rectangle (degenerate for a single point: 0)."""
    return (b[1] - b[0]) * (b[3] - b[2])


def bbox_enlargement(a, b):
    """How much bigger a must become to contain b - the greedy R-tree heuristic."""
    return bbox_area(bbox_union(a, b)) - bbox_area(a)


def bbox_overlap(a, b):
    """Do two rectangles intersect?"""
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def node_bbox(node):
    """The MBR of all entries of a node (recomputed after a child grows or splits)."""
    bb = node["entries"][0][0]
    for e in node["entries"][1:]:
        bb = bbox_union(bb, e[0])
    return bb


def rtree_new(max_entries=8, min_entries=3):
    """An empty R-tree. One node = one dictionary: leaf flag + list of [bbox, child | item]."""
    return {"root": {"leaf": True, "entries": []}, "max": max_entries, "min": min_entries}


def rtree_split(node, min_entries):
    """Quadratic split: start from the two entries that waste the most area together, then give
    every other entry to the group that has to grow the least. Returns the new sibling node."""
    entries = node["entries"]
    worst, seeds = -math.inf, (0, 1)
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            waste = (bbox_area(bbox_union(entries[i][0], entries[j][0]))
                     - bbox_area(entries[i][0]) - bbox_area(entries[j][0]))
            if waste > worst:
                worst, seeds = waste, (i, j)
    i, j = seeds
    g1, g2 = [entries[i]], [entries[j]]
    b1, b2 = entries[i][0], entries[j][0]
    rest = [e for k, e in enumerate(entries) if k not in seeds]
    while rest:
        e = rest.pop(0)
        if len(g1) + len(rest) < min_entries:               # g1 must take everything left
            g1.append(e)
            b1 = bbox_union(b1, e[0])
            continue
        if len(g2) + len(rest) < min_entries:
            g2.append(e)
            b2 = bbox_union(b2, e[0])
            continue
        e1, e2 = bbox_enlargement(b1, e[0]), bbox_enlargement(b2, e[0])
        if e1 < e2 or (e1 == e2 and bbox_area(b1) <= bbox_area(b2)):
            g1.append(e)
            b1 = bbox_union(b1, e[0])
        else:
            g2.append(e)
            b2 = bbox_union(b2, e[0])
    node["entries"] = g1
    return {"leaf": node["leaf"], "entries": g2}


def rtree_insert(tree, box, item):
    """Insert one rectangle (or point) into whichever leaf needs the least enlargement."""
    def rec(node):
        if node["leaf"]:
            node["entries"].append([box, item])
        else:
            best = min(node["entries"], key=lambda e: (bbox_enlargement(e[0], box), bbox_area(e[0])))
            sibling = rec(best[1])
            best[0] = node_bbox(best[1])                    # the child's MBR may have grown
            if sibling is not None:
                node["entries"].append([node_bbox(sibling), sibling])
        return rtree_split(node, tree["min"]) if len(node["entries"]) > tree["max"] else None

    root = tree["root"]
    sibling = rec(root)
    if sibling is not None:                                 # the root itself split -> grow upwards
        tree["root"] = {"leaf": False, "entries": [[node_bbox(root), root],
                                                   [node_bbox(sibling), sibling]]}


def rtree_window(tree, box):
    """Every item whose rectangle intersects `box`; returns (items, nodes_visited)."""
    out, visited, stack = [], 0, [tree["root"]]
    while stack:
        node = stack.pop()
        visited += 1
        for bb, obj in node["entries"]:
            if bbox_overlap(bb, box):
                if node["leaf"]:
                    out.append(obj)
                else:
                    stack.append(obj)
    return out, visited


def rtree_shape(tree):
    """(nodes, leaves, height) of the tree - what an R-tree costs in memory per stored object."""
    nodes, leaves, height, stack = 0, 0, 0, [(tree["root"], 1)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        height = max(height, depth)
        if node["leaf"]:
            leaves += 1
        else:
            stack.extend((c, depth + 1) for _, c in node["entries"])
    return nodes, leaves, height


def rtree_build(points, max_entries=8):
    """Build an R-tree over points (n×2 of [lon, lat]) - the order matters, so no shuffling."""
    tree = rtree_new(max_entries)
    for i, (x, y) in enumerate(points):
        rtree_insert(tree, (float(x), float(x), float(y), float(y)), i)
    return tree


print("R-tree ready: rtree_build, rtree_insert (quadratic split), rtree_window, rtree_shape")
