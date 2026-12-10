# ==========================================================================
#  Stage 2.1 - linked list, stack and queue built from dictionaries
# ==========================================================================
def ll_new(items=()):
    """Linked list handle {"head", "tail", "size"}; a node is {"val": ..., "next": ...}."""
    ll = {"head": None, "tail": None, "size": 0}
    for v in items:
        ll_append(ll, v)
    return ll


def ll_append(ll, val):
    """O(1) - append at the tail (the tail pointer is stored in the handle)."""
    node = {"val": val, "next": None}
    if ll["head"] is None:
        ll["head"] = node
    else:
        ll["tail"]["next"] = node
    ll["tail"] = node
    ll["size"] += 1
    return node


def ll_push_front(ll, val):
    """O(1) - prepend."""
    node = {"val": val, "next": ll["head"]}
    ll["head"] = node
    if ll["tail"] is None:
        ll["tail"] = node
    ll["size"] += 1
    return node


def ll_insert_after(ll, node, val):
    """O(1) - insert after a node we already hold (finding it would cost O(n))."""
    new = {"val": val, "next": node["next"]}
    node["next"] = new
    if ll["tail"] is node:
        ll["tail"] = new
    ll["size"] += 1
    return new


def ll_remove_after(ll, node):
    """O(1) - delete the successor of `node` and return its value."""
    victim = node["next"]
    if victim is None:
        return None
    node["next"] = victim["next"]
    if ll["tail"] is victim:
        ll["tail"] = node
    ll["size"] -= 1
    return victim["val"]


def ll_pop_front(ll):
    """O(1) - delete the first node (a stack pop / queue dequeue)."""
    node = ll["head"]
    if node is None:
        return None
    ll["head"] = node["next"]
    if ll["head"] is None:
        ll["tail"] = None
    ll["size"] -= 1
    return node["val"]


def ll_find(ll, value):
    """O(n) - linear search; returns (node, number of visited nodes)."""
    steps, node = 0, ll["head"]
    while node is not None:
        steps += 1
        if node["val"] == value:
            return node, steps
        node = node["next"]
    return None, steps


def ll_nth(ll, k):
    """O(k) - the k-th node (0-based)."""
    node = ll["head"]
    for _ in range(k):
        node = node["next"]
    return node


def ll_to_list(ll):
    out, node = [], ll["head"]
    while node is not None:
        out.append(node["val"])
        node = node["next"]
    return out


# ---- stack: two implementations with the same interface ----
def stack_push_array(st, v):
    st.append(v)                       # amortised Θ(1)


def stack_pop_array(st):
    return st.pop()                    # Θ(1) from the end


def stack_push_linked(ll, v):
    return ll_push_front(ll, v)        # Θ(1)


def stack_pop_linked(ll):
    return ll_pop_front(ll)            # Θ(1)


# ---- queue: list.pop(0) shifts the whole array, the linked list does not ----
def queue_push_array(q, v):
    q.append(v)


def queue_pop_array(q):
    return q.pop(0)                    # Θ(n) !!


def queue_push_linked(ll, v):
    return ll_append(ll, v)            # Θ(1) thanks to the tail pointer


queue_pop_linked = ll_pop_front        # Θ(1)


st = []
for i in range(5):
    stack_push_array(st, i)
ll = ll_new([0, 1, 2])
ll_push_front(ll, -1)
ll_insert_after(ll, ll_nth(ll, 1), 99)
print("stack  (array) :", st, "-> pop:", stack_pop_array(st))
print("linked list    :", ll_to_list(ll), "| size field:", ll["size"],
      "| pop front:", ll_pop_front(ll), "->", ll_to_list(ll))
print("search 2 in the list:", ll_find(ll, 2)[1], "visited nodes")
