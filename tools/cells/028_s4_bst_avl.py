# ==========================================================================
#  Stage 4.1 - BST and AVL tree, nodes as plain dictionaries
# ==========================================================================
# A node is {"key": ..., "payload": ..., "left": node|None, "right": node|None}.
# The key of every listing is the pair (price, listing_id): unique, and ordered by price.
def tree_key(price, listing_id):
    """Prices repeat, listing ids do not: the pair is unique and still sorts by price."""
    return (float(price), int(listing_id))


def bst_node(key, payload=None):
    return {"key": key, "payload": payload, "left": None, "right": None}


def bst_insert(root, key, payload=None):
    """Iterative insert (a sorted input would make a recursive one 50 000 levels deep).

    Returns (root, steps) - steps = nodes visited, i.e. the height at which the key landed.
    """
    node = bst_node(key, payload)
    if root is None:
        return node, 0
    cur, steps = root, 0
    while True:
        steps += 1
        if key < cur["key"]:
            if cur["left"] is None:
                cur["left"] = node
                return root, steps
            cur = cur["left"]
        elif key > cur["key"]:
            if cur["right"] is None:
                cur["right"] = node
                return root, steps
            cur = cur["right"]
        else:
            cur["payload"] = payload          # the key exists: overwrite the payload
            return root, steps


def bst_build(keys):
    """Build from a sequence of keys; returns (root, total steps, max steps)."""
    root, total, worst = None, 0, 0
    for k in keys:
        root, steps = bst_insert(root, k, k)
        total += steps
        worst = max(worst, steps)
    return root, total, worst


def tree_search(root, key):
    """Iterative search in any binary tree of this shape (BST or AVL): (payload, steps)."""
    cur, steps = root, 0
    while cur is not None:
        steps += 1
        if key < cur["key"]:
            cur = cur["left"]
        elif key > cur["key"]:
            cur = cur["right"]
        else:
            return cur["payload"], steps
    return None, steps


def tree_height(root):
    """Height in edges, computed with an explicit stack: the tree may be a 50 000-node chain."""
    if root is None:
        return -1
    best, stack = 0, [(root, 0)]
    while stack:
        node, d = stack.pop()
        if d > best:
            best = d
        if node["left"] is not None:
            stack.append((node["left"], d + 1))
        if node["right"] is not None:
            stack.append((node["right"], d + 1))
    return best


def tree_range(root, lo, hi):
    """Keys in [lo, hi] in sorted order, pruning the subtrees that cannot contain an answer.

    An in-order walk with an explicit stack: descend left only while key >= lo, stop as soon as a
    popped key > hi (everything after it is larger).  Θ(log n + answers) for a balanced tree.
    """
    out, stack, cur = [], [], root
    while stack or cur is not None:
        while cur is not None:
            if cur["key"] >= lo:
                stack.append(cur)
                cur = cur["left"]
            else:
                cur = cur["right"]          # the whole left subtree is below lo
        cur = stack.pop()
        if cur["key"] > hi:
            break                           # pruned: nothing further right fits
        out.append((cur["key"], cur["payload"]))
        cur = cur["right"]
    return out

# ---- AVL: the same node plus a height field, rebalanced after every insert -----------------
def avl_node(key, payload=None):
    return {"key": key, "payload": payload, "left": None, "right": None, "h": 1}


def avl_h(node):
    return node["h"] if node is not None else 0


def avl_fix(node):
    node["h"] = 1 + max(avl_h(node["left"]), avl_h(node["right"]))
    return node


def avl_rot_right(z):
    r"""      z              y
            / \           /   \
           y   T4   ->   x     z
          / \               /   \
         x   T3            T3    T4   """
    y = z["left"]
    z["left"] = y["right"]
    y["right"] = z
    avl_fix(z)
    return avl_fix(y)


def avl_rot_left(z):
    """The mirror image: the right child y becomes the new root of the subtree."""
    y = z["right"]
    z["right"] = y["left"]
    y["left"] = z
    avl_fix(z)
    return avl_fix(y)


def avl_balance(node):
    return avl_h(node["left"]) - avl_h(node["right"])


def avl_insert(node, key, payload=None, stats=None):
    """Recursive insert + rebalance (safe: an AVL tree is never deeper than 1.44 log2 n).

    `stats` counts the rotation cases, so the notebook can print which ones really happened.
    """
    if node is None:
        return avl_node(key, payload)
    if key < node["key"]:
        node["left"] = avl_insert(node["left"], key, payload, stats)
    elif key > node["key"]:
        node["right"] = avl_insert(node["right"], key, payload, stats)
    else:
        node["payload"] = payload
        return node
    avl_fix(node)
    bal = avl_balance(node)
    if bal > 1:                                  # left heavy
        if key > node["left"]["key"]:            # Left-Right: rotate the child first
            node["left"] = avl_rot_left(node["left"])
            if stats is not None:
                stats["LR"] = stats.get("LR", 0) + 1
        elif stats is not None:
            stats["LL"] = stats.get("LL", 0) + 1
        return avl_rot_right(node)
    if bal < -1:                                 # right heavy
        if key < node["right"]["key"]:           # Right-Left
            node["right"] = avl_rot_right(node["right"])
            if stats is not None:
                stats["RL"] = stats.get("RL", 0) + 1
        elif stats is not None:
            stats["RR"] = stats.get("RR", 0) + 1
        return avl_rot_left(node)
    return node


def avl_build(keys, stats=None):
    root = None
    for k in keys:
        root = avl_insert(root, k, k, stats)
    return root


def avl_check(root):
    """Verify the AVL invariant and the stored heights: returns (height, ok, nodes)."""
    if root is None:
        return 0, True, 0
    hl, ok_l, nl = avl_check(root["left"])
    hr, ok_r, nr = avl_check(root["right"])
    ok = ok_l and ok_r and abs(hl - hr) <= 1 and root["h"] == 1 + max(hl, hr)
    return 1 + max(hl, hr), ok, 1 + nl + nr


print("trees ready: bst_build / avl_build / tree_search / tree_height / tree_range / avl_check")
