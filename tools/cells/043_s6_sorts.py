# ==========================================================================
#  Stage 6 - seven hand-written sorts (plus a linear one), comparisons counted on demand
# ==========================================================================
# Convention: a sort takes a list, sorts it in place and returns it.  `cnt` is None or a one-element
# list used as a counter, so that the counting costs nothing in the timed runs, and `DEPTH` records how
# deep the recursion actually went (the two recursive sorts update it themselves).
DEPTH = [0, 0]        # merge sort: current depth, deepest depth seen
QDEPTH = [0, 0]       # quick sort: current depth, deepest depth seen


def ins_sort(a, cnt=None):
    """Insertion sort: Θ(n²) comparisons, Θ(n) on almost-sorted data, stable, Θ(1) memory."""
    for i in range(1, len(a)):
        x = a[i]
        j = i - 1
        while j >= 0:
            if cnt is not None:
                cnt[0] += 1
            if a[j] <= x:
                break
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x
    return a


def sel_sort(a, cnt=None):
    """Selection sort: always Θ(n²) comparisons, but at most n−1 swaps."""
    n = len(a)
    for i in range(n - 1):
        m = i
        for j in range(i + 1, n):
            if cnt is not None:
                cnt[0] += 1
            if a[j] < a[m]:
                m = j
        if m != i:
            a[i], a[m] = a[m], a[i]
    return a


def bub_sort(a, cnt=None):
    """Bubble sort with the early exit: Θ(n) on sorted input, Θ(n²) otherwise."""
    for end in range(len(a) - 1, 0, -1):
        swapped = False
        for j in range(end):
            if cnt is not None:
                cnt[0] += 1
            if a[j + 1] < a[j]:
                a[j], a[j + 1] = a[j + 1], a[j]
                swapped = True
        if not swapped:
            break
    return a


SHELL_GAPS = (1, 4, 10, 19, 39, 109, 229, 559, 1209, 2479, 6001, 14001, 32001)


def shell_sort(a, cnt=None):
    """Shell sort with Ciura's gaps: in place, no recursion, ≈Θ(n^1.3) on random data."""
    n = len(a)
    gaps = [g for g in SHELL_GAPS if g < n] or [1]
    for gap in reversed(gaps):
        for i in range(gap, n):
            x = a[i]
            j = i
            while j >= gap:
                if cnt is not None:
                    cnt[0] += 1
                if a[j - gap] <= x:
                    break
                a[j] = a[j - gap]
                j -= gap
            a[j] = x
    return a


def merge_sort(a, cnt=None):
    """Top-down merge sort: Θ(n log n) in every case, stable, Θ(n) extra memory."""
    DEPTH[0] += 1
    if DEPTH[0] > DEPTH[1]:
        DEPTH[1] = DEPTH[0]
    n = len(a)
    if n > 1:
        mid = n // 2
        left = merge_sort(a[:mid], cnt)
        right = merge_sort(a[mid:], cnt)
        i = j = k = 0
        nl, nr = len(left), len(right)
        while i < nl and j < nr:
            if cnt is not None:
                cnt[0] += 1
            if right[j] < left[i]:
                a[k] = right[j]
                j += 1
            else:                                    # left first on ties -> stable
                a[k] = left[i]
                i += 1
            k += 1
        while i < nl:
            a[k] = left[i]
            i += 1
            k += 1
        while j < nr:
            a[k] = right[j]
            j += 1
            k += 1
    DEPTH[0] -= 1
    return a


def _partition(a, lo, hi, pivot, cnt):
    """Lomuto partition around a[lo]; returns the final position of the pivot."""
    if pivot == "first":
        i = lo
    elif pivot == "last":
        i = hi
    else:                                            # median of a[lo], a[mid], a[hi]
        mid = (lo + hi) // 2
        cand = sorted(((a[lo], lo), (a[mid], mid), (a[hi], hi)))
        i = cand[1][1]
    a[lo], a[i] = a[i], a[lo]
    x = a[lo]
    i = lo
    for j in range(lo + 1, hi + 1):
        if cnt is not None:
            cnt[0] += 1
        if a[j] < x:
            i += 1
            a[i], a[j] = a[j], a[i]
    a[lo], a[i] = a[i], a[lo]
    return i


def quick_sort(a, cnt=None, pivot="median3", lo=0, hi=None):
    """Quick sort, naive recursion (both halves), median-of-three by default: Θ(n log n) expected."""
    if hi is None:
        hi = len(a) - 1
    QDEPTH[0] += 1
    if QDEPTH[0] > QDEPTH[1]:
        QDEPTH[1] = QDEPTH[0]
    if lo < hi:
        p = _partition(a, lo, hi, pivot, cnt)
        quick_sort(a, cnt, pivot, lo, p - 1)
        quick_sort(a, cnt, pivot, p + 1, hi)
    QDEPTH[0] -= 1
    return a


def quick_sort_tail(a, cnt=None, pivot="median3", lo=0, hi=None):
    """The same sort with tail-recursion elimination: recurse into the smaller half only, so the stack
    is Θ(log n) even in the worst case (the larger half is handled by a loop)."""
    if hi is None:
        hi = len(a) - 1
    QDEPTH[0] += 1
    if QDEPTH[0] > QDEPTH[1]:
        QDEPTH[1] = QDEPTH[0]
    while lo < hi:
        p = _partition(a, lo, hi, pivot, cnt)
        if p - lo < hi - p:
            quick_sort_tail(a, cnt, pivot, lo, p - 1)
            lo = p + 1
        else:
            quick_sort_tail(a, cnt, pivot, p + 1, hi)
            hi = p - 1
    QDEPTH[0] -= 1
    return a


def _partition3(a, lo, hi, cnt):
    """Dutch national flag partition: < pivot | == pivot | > pivot. Equal keys end up in the middle."""
    mid = (lo + hi) // 2
    cand = sorted(((a[lo], lo), (a[mid], mid), (a[hi], hi)))
    a[lo], a[cand[1][1]] = a[cand[1][1]], a[lo]
    x = a[lo]
    lt, i, gt = lo, lo, hi
    while i <= gt:
        if cnt is not None:
            cnt[0] += 1
        if a[i] < x:
            a[lt], a[i] = a[i], a[lt]
            lt += 1
            i += 1
        elif a[i] > x:
            a[gt], a[i] = a[i], a[gt]
            gt -= 1
        else:
            i += 1
    return lt, gt


def quick3_sort(a, cnt=None, lo=0, hi=None):
    """Quick sort with a 3-way partition: the keys equal to the pivot are split off once and never
    visited again, so the stack is Θ(log d) in the number of *distinct* keys - the cure for the
    duplicate-heavy key of this portal (price per m² has many ties)."""
    if hi is None:
        hi = len(a) - 1
    QDEPTH[0] += 1
    if QDEPTH[0] > QDEPTH[1]:
        QDEPTH[1] = QDEPTH[0]
    if lo < hi:
        lt, gt = _partition3(a, lo, hi, cnt)
        quick3_sort(a, cnt, lo, lt - 1)
        quick3_sort(a, cnt, gt + 1, hi)
    QDEPTH[0] -= 1
    return a


def _sift_max_counting(a, i, n, cnt):
    """heap_sift_down_max from Stage 5.1, with a comparison counter."""
    while True:
        big = i
        l, r = 2 * i + 1, 2 * i + 2
        if l < n:
            if cnt is not None:
                cnt[0] += 1
            if a[l] > a[big]:
                big = l
        if r < n:
            if cnt is not None:
                cnt[0] += 1
            if a[r] > a[big]:
                big = r
        if big == i:
            return
        a[i], a[big] = a[big], a[i]
        i = big


def heap_sort(a, cnt=None):
    """Heap sort: Θ(n log n) in every case, Θ(1) memory, not stable."""
    n = len(a)
    for i in range(n // 2 - 1, -1, -1):
        _sift_max_counting(a, i, n, cnt)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        _sift_max_counting(a, 0, end, cnt)
    return a


def radix_sort(a, bits=8):
    """LSD radix sort on non-negative ints, base 2^bits: Θ(passes·(n + base)), stable, Θ(n) memory.
    It never compares two keys, which is why the Ω(n log n) bound does not apply to it."""
    if not a:
        return a
    base, mask = 1 << bits, (1 << bits) - 1
    passes = max(1, (max(a).bit_length() + bits - 1) // bits)
    buf, out = list(a), [0] * len(a)
    for p in range(passes):
        shift = p * bits
        buck = [0] * base
        for x in buf:
            buck[(x >> shift) & mask] += 1
        s = 0
        for d in range(base):
            buck[d], s = s, s + buck[d]
        for x in buf:
            d = (x >> shift) & mask
            out[buck[d]] = x
            buck[d] += 1
        buf, out = out, buf
    return buf


SORTS = [("insertion", ins_sort), ("selection", sel_sort), ("bubble", bub_sort),
         ("shell", shell_sort), ("merge", merge_sort), ("quick (median3)", quick_sort),
         ("heap", heap_sort)]
QUADRATIC = ["insertion", "selection", "bubble"]


def merge_sort_depth(keys):
    DEPTH[0], DEPTH[1] = 0, 0
    merge_sort(list(keys))
    return DEPTH[1]


def quick_sort_depth(keys, pivot="median3", tail=False):
    """Deepest stack frame reached; if Python's recursion limit stops the sort, the depth reached is
    returned (which is the limit) instead of raising - the caller reports the saturation."""
    QDEPTH[0], QDEPTH[1] = 0, 0
    fn = quick_sort_tail if tail else quick_sort
    try:
        fn(list(keys), None, pivot)
    except RecursionError:
        pass
    return QDEPTH[1]


def quick3_sort_depth(keys):
    """Depth of the 3-way quick sort on the same key - the cure for duplicate keys."""
    QDEPTH[0], QDEPTH[1] = 0, 0
    try:
        quick3_sort(list(keys))
    except RecursionError:
        pass
    return QDEPTH[1]


def stability_of(sort_fn, keys):
    """Count the pairs of equal keys whose original order was swapped.

    The records are one-element tuples, so a sort that compares whole elements still sees only the key;
    the original position is recovered from the object identity, outside the comparison."""
    recs = [(k,) for k in keys]
    ident = {id(r): i for i, r in enumerate(recs)}
    sort_fn(recs)
    bad = 0
    for i in range(1, len(recs)):
        if recs[i - 1][0] == recs[i][0] and ident[id(recs[i - 1])] > ident[id(recs[i])]:
            bad += 1
    return bad
