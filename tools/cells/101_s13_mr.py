# ==========================================================================
#  Stage 13.1 - a mini MapReduce, and the three ways to join two tables
# ==========================================================================
def mr_splits(rows, p):
    """Cut the input into p contiguous blocks - the splits one mapper each reads.

    Contiguous blocks are what a file system gives you for free (one HDFS block, one CSV part);
    they are *not* a random sample, which is why a reducer's load depends on the partitioner."""
    p = max(1, min(p, len(rows)))
    size = (len(rows) + p - 1) // p
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def mr_map(split, mapper):
    """Map one split: zero or more (key, value) pairs per input row. Θ(|split|) - the only parallel phase."""
    out = []
    extend = out.extend
    for row in split:
        extend(mapper(row))
    return out


def mr_shuffle(pairs, reducers):
    """Partition every pair by key into `reducers` buckets - poly_hash from Stage 3, so it is reproducible."""
    buckets = [[] for _ in range(reducers)]
    for k, v in pairs:
        buckets[poly_hash(k) % reducers].append((k, v))
    return buckets


def mr_reduce(bucket, reducer, unit):
    """Sort one bucket by key, then fold the values of each key: Θ(m log m) for a bucket of m pairs."""
    bucket.sort()
    out, i, m = [], 0, len(bucket)
    while i < m:
        key, acc = bucket[i][0], unit()
        while i < m and bucket[i][0] == key:
            acc = reducer(acc, bucket[i][1])
            i += 1
        out.append((key, acc))
    return out


def _mr_worker(conn, split, mapper, reducers):
    """Child process: map its own split and pre-partition the result, then hand the buckets to the parent.

    `fork` is used, so the child inherits `mapper` and the lookup tables without pickling them - which is
    also why the only thing that crosses the pipe is data."""
    try:
        conn.send(mr_shuffle(mr_map(split, mapper), reducers))
    except BaseException as exc:                     # a crash in a child must not hang the parent
        conn.send(exc)
    finally:
        conn.close()


def mr_run(rows, mapper, reducer, unit, p=1, reducers=4):
    """One MapReduce job: split → map (p processes) → shuffle → reduce (one reducer per bucket).

    Returns the result and the time of each phase, so the parallel fraction can be measured instead of
    assumed. p = 1 runs the same code in-process and is the baseline every speed-up is quoted against."""
    splits = mr_splits(rows, p)
    t0 = time.perf_counter()
    if len(splits) <= 1:
        parts = [mr_shuffle(mr_map(splits[0], mapper), reducers)] if splits else [[] for _ in range(reducers)]
    else:
        mp = multiprocessing.get_context("fork")
        procs, recv = [], []
        for split in splits:
            parent_end, child_end = mp.Pipe(duplex=False)
            pr = mp.Process(target=_mr_worker, args=(child_end, split, mapper, reducers))
            pr.start()
            child_end.close()
            procs.append(pr)
            recv.append(parent_end)
        parts = []
        for parent_end in recv:                      # collect while the other workers still run
            parts.append(parent_end.recv())
            parent_end.close()
        for pr in procs:
            pr.join()
        for part in parts:
            if isinstance(part, BaseException):
                raise part
    t_map = time.perf_counter() - t0                # map + transfer: everything the workers do

    t1 = time.perf_counter()
    result = {}
    for r in range(reducers):
        bucket = list(itertools.chain.from_iterable(part[r] for part in parts))
        for key, val in mr_reduce(bucket, reducer, unit):
            result[key] = val
    t_reduce = time.perf_counter() - t1             # shuffle-merge, sort and reduce: the serial tail

    return {"result": result, "workers": len(splits), "t_map": t_map, "t_reduce": t_reduce,
            "pairs": sum(len(b) for part in parts for b in part),
            "bucket sizes": [len(b) for part in parts for b in part]}


# ---------------------------------------------------------------- partitioning
def partition_hash(keys, parts):
    """Hash partition: bucket = poly_hash(key) mod parts. Expected balance, no guarantee - one hot key
    still lands whole in one bucket, which is exactly the skew Stage 13.3 measures."""
    out = [[] for _ in range(parts)]
    for k in keys:
        out[poly_hash(k) % parts].append(k)
    return out


def partition_range(values, parts):
    """Range partition: sort, then cut the sorted sequence into `parts` equal counts.

    Perfectly balanced *on this data* - and brittle on new data: an insert lands wherever its key sorts,
    so one range can take everything after it."""
    s = sorted(values)
    per = max(1, (len(s) + parts - 1) // parts)
    return [s[i:i + per] for i in range(0, len(s), per)]


def partition_skew(buckets):
    """Largest bucket / mean bucket, and the share of the whole that sits in the largest one."""
    sizes = [len(b) for b in buckets]
    mean = sum(sizes) / len(sizes)
    return {"buckets": len(sizes), "rows": sum(sizes), "max bucket": max(sizes), "mean bucket": mean,
            "skew (max/mean)": max(sizes) / mean, "hot share": max(sizes) / sum(sizes)}



# ---------------------------------------------------------------- joining two tables
def join_hash(small, big, key_small, key_big):
    """Build a hash index on the small side, stream the big side through it: Θ(|small| + |big|).

    The build side must fit in memory; the probe side is read once and never stored."""
    index = defaultdict(list)
    for r in small:
        index[key_small(r)].append(r)
    out, hit = [], index.get
    for r in big:
        for s in hit(key_big(r), ()):
            out.append((s, r))
    return out


def join_sortmerge(a, b, key_a, key_b):
    """Sort both sides by key and merge the two streams: Θ(n log n) for the sorts, Θ(n) for the merge.

    No table has to fit anywhere, which is why it is the fallback when neither side is small."""
    ka, kb = sorted(a, key=key_a), sorted(b, key=key_b)
    out, i, j = [], 0, 0
    while i < len(ka) and j < len(kb):
        x, y = key_a(ka[i]), key_b(kb[j])
        if x < y:
            i += 1
        elif x > y:
            j += 1
        else:
            xs, ys = [], []
            while i < len(ka) and key_a(ka[i]) == x:
                xs.append(ka[i])
                i += 1
            while j < len(kb) and key_b(kb[j]) == x:
                ys.append(kb[j])
                j += 1
            out.extend((s, t) for s in xs for t in ys)
    return out


def _join_broadcast_worker(conn, split, small, key_small, key_big):
    """Child process: join its own split of the big table against the whole small table (map-side join)."""
    try:
        conn.send(join_hash(small, split, key_small, key_big))
    except BaseException as exc:
        conn.send(exc)
    finally:
        conn.close()


def join_broadcast(small, big, key_small, key_big, p=4):
    """Map-side join: every worker owns a copy of the small table and joins its split locally - no shuffle.

    The small table is replicated p times over the network in a real cluster, so this only pays when it
    fits in memory. With `fork` the copy is copy-on-write: the pages are shared until a worker writes to
    them, which is why the measured time is far better than p full copies would be."""
    splits = mr_splits(big, p)
    t0 = time.perf_counter()
    if len(splits) <= 1:
        out = join_hash(small, big, key_small, key_big)
    else:
        mp = multiprocessing.get_context("fork")
        procs, recv = [], []
        for split in splits:
            parent_end, child_end = mp.Pipe(duplex=False)
            pr = mp.Process(target=_join_broadcast_worker, args=(child_end, split, small, key_small, key_big))
            pr.start()
            child_end.close()
            procs.append(pr)
            recv.append(parent_end)
        out = []
        for parent_end in recv:
            part = parent_end.recv()
            parent_end.close()
            if isinstance(part, BaseException):
                raise part
            out.extend(part)
        for pr in procs:
            pr.join()
    return out, time.perf_counter() - t0

