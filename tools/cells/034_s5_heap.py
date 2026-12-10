# ==========================================================================
#  Stage 5.1 - a binary min-heap on a plain list (no pointers: the shape is implied by the index)
# ==========================================================================
# The array is the tree:  A[i] has children A[2i+1], A[2i+2] and parent A[(i-1)//2].
# Items are compared directly, so a payload must come as a tuple (key, value): key first.
def heap_parent(i):
    return (i - 1) // 2


def heap_children(i):
    return 2 * i + 1, 2 * i + 2


def heap_sift_up(h, i):
    """Restore the invariant upwards from position i; returns the number of swaps."""
    swaps = 0
    while i > 0:
        p = heap_parent(i)
        if h[i] < h[p]:
            h[i], h[p] = h[p], h[i]
            i, swaps = p, swaps + 1
        else:
            break
    return swaps


def heap_sift_down(h, i, size=None):
    """Restore the invariant downwards from i (a smaller element wins); returns the swaps."""
    size = len(h) if size is None else size
    swaps = 0
    while True:
        left, right = heap_children(i)
        small = i
        if left < size and h[left] < h[small]:
            small = left
        if right < size and h[right] < h[small]:
            small = right
        if small == i:
            return swaps
        h[i], h[small] = h[small], h[i]
        i, swaps = small, swaps + 1


def heap_sift_down_max(h, i, size):
    """The same sift down with the comparison flipped: for heapsort's max-heap."""
    swaps = 0
    while True:
        left, right = heap_children(i)
        big = i
        if left < size and h[left] > h[big]:
            big = left
        if right < size and h[right] > h[big]:
            big = right
        if big == i:
            return swaps
        h[i], h[big] = h[big], h[i]
        i, swaps = big, swaps + 1


def heap_push(h, item):
    """Θ(log n): append at the end (keeps the tree complete), then sift up towards the root."""
    h.append(item)
    return heap_sift_up(h, len(h) - 1)


def heap_pop(h):
    """Θ(log n): take the root, move the last leaf there, sift it down."""
    if not h:
        raise IndexError("pop from an empty heap")
    top = h[0]
    last = h.pop()
    if h:
        h[0] = last
        heap_sift_down(h, 0)
    return top


def heap_peek(h):
    return h[0] if h else None


def heap_build(items):
    """Floyd's Θ(n) build: the second half of the array are leaves, so only n/2 nodes need a sift."""
    h = list(items)
    for i in range(len(h) // 2 - 1, -1, -1):
        heap_sift_down(h, i)
    return h


def heap_valid(h):
    """Check the invariant: every child is ≥ its parent."""
    return all(h[heap_parent(i)] <= h[i] for i in range(1, len(h)))


def heapsort(items):
    """Θ(n log n) in place, Θ(1) extra memory: a max-heap puts the maximum at the end of the
    shrinking array, so the sorted part grows from the right."""
    h = list(items)
    for i in range(len(h) // 2 - 1, -1, -1):
        heap_sift_down_max(h, i, len(h))
    for end in range(len(h) - 1, 0, -1):
        h[0], h[end] = h[end], h[0]          # the current maximum goes into its final position
        heap_sift_down_max(h, 0, end)
    return h


def topk_stream(items, k):
    """The k largest items of a stream with a min-heap of size k: Θ(n log k) time, Θ(k) memory."""
    heap, seen = [], 0
    for item in items:
        seen += 1
        if len(heap) < k:
            heap_push(heap, item)
        elif item > heap[0]:          # the smallest of the current top-k is at the root
            heap[0] = item
            heap_sift_down(heap, 0)
    return heap, seen


def heap_levels(h):
    """The array cut into tree levels - for printing a small heap."""
    out, i, width = [], 0, 1
    while i < len(h):
        out.append(h[i:i + width])
        i, width = i + width, width * 2
    return out
