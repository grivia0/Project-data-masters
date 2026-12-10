# ==========================================================================
#  Stage 8.1 - LSM tree: skip-list memtable -> immutable SSTable on disk
#  (the write path of every key-value store: Cassandra, RocksDB, LevelDB)
# ==========================================================================
SST_BLOCK = 8          # rows per block: the unit the sparse index points at (LevelDB: ~4 KB)


def sst_write(path, items):
    """Write sorted (key, value) items to a CSV file and build the sparse block index.

    This is the immutable SSTable: rows are appended in key order, so writing is one
    sequential pass, and every SST_BLOCK-th key is remembered with its byte offset,
    which turns a lookup into one binary search plus one block read.
    """
    keys = []
    with open(path, "wb") as f:
        for i, (k, v) in enumerate(items):
            if i % SST_BLOCK == 0:
                keys.append((k, f.tell()))          # byte offset of this block
            f.write(f"{k},{v[0]},{v[1]},{v[2]}\n".encode())
    return {"path": path, "seq": 0, "n": len(items), "size": os.path.getsize(path),
            "keys": [k for k, _ in keys], "offsets": [o for _, o in keys],
            "min": items[0][0] if items else None, "max": items[-1][0] if items else None}


def sst_rows(sst):
    """Stream (key, value) out of an SSTable in key order - one line at a time."""
    with open(sst["path"], "rb") as f:
        for line in f:
            k, p, a, d = line.decode().rstrip("\n").split(",")
            yield int(k), (float(p), float(a), int(d))


def sst_lookup(sst, key):
    """One seek + one block scan: returns (value, rows_scanned). Absent -> (None, rows)."""
    if sst["n"] == 0 or key < sst["min"] or key > sst["max"]:
        return None, 0                              # zone map: the range prunes the file for free
    i = bisect.bisect_right(sst["keys"], key) - 1
    if i < 0:
        return None, 0
    with open(sst["path"], "rb") as f:
        f.seek(sst["offsets"][i])
        rows = 0
        for _ in range(SST_BLOCK):                  # a block is at most SST_BLOCK rows
            line = f.readline()
            if not line:
                break
            rows += 1
            k, p, a, d = line.decode().rstrip("\n").split(",")
            if int(k) == key:
                return (float(p), float(a), int(d)), rows
            if int(k) > key:
                break                               # sorted: nothing further in this block
    return None, rows


def lsm_new(root, mem_limit=64, compact_at=4, seed=SEED):
    """A log-structured merge tree is a dict: one memtable, one list of levels, counters."""
    os.makedirs(root, exist_ok=True)
    return {"dir": root, "mem": skip_new(seed), "mem_limit": mem_limit, "compact_at": compact_at,
            "files": [], "seq": 0, "seed": seed, "trace": [],
            "stats": {"puts": 0, "flushes": 0, "compactions": 0, "bytes_written": 0, "bytes_read": 0}}


def mem_put(mem, key, val):
    """A memtable is a *map*: an equal key replaces the old value instead of adding a node.

    (The stage-1 skip list is a list, not a map, so the LSM owns this one-line difference:
    without it a second write of the same key would flush two rows with that key.)
    """
    x = mem["head"]
    for i in range(mem["level"] - 1, -1, -1):
        nxt = x["next"][i]
        while nxt is not None and nxt["key"] < key:
            x, nxt = nxt, nxt["next"][i]
    cand = x["next"][0]
    if cand is not None and cand["key"] == key:
        cand["val"] = val
        return False
    skip_insert(mem, key, val)
    return True


def lsm_put(lsm, key, val):
    """Write = insert into the memtable (a skip list, Θ(log n)); flush when it is full."""
    mem_put(lsm["mem"], key, val)
    lsm["stats"]["puts"] += 1
    if lsm["mem"]["size"] >= lsm["mem_limit"]:
        lsm_flush(lsm)


def lsm_flush(lsm):
    """Freeze the memtable into a new SSTable: sequential I/O, and nothing is ever edited."""
    items = skip_to_list(lsm["mem"])
    if not items:
        return None
    lsm["seq"] += 1
    sst = sst_write(os.path.join(lsm["dir"], f"sst_{lsm['seq']:05d}.csv"), items)
    sst["seq"] = lsm["seq"]
    lsm["files"].append(sst)                        # files are kept oldest -> newest
    lsm["stats"]["flushes"] += 1
    lsm["stats"]["bytes_written"] += sst["size"]
    lsm["seed"] += 1
    lsm["mem"] = skip_new(lsm["seed"])              # a fresh memtable, the old one is now on disk
    if lsm["compact_at"] and len(lsm["files"]) > lsm["compact_at"]:
        lsm_compact(lsm)
    lsm["trace"].append((lsm["stats"]["puts"], len(lsm["files"]), lsm["stats"]["bytes_written"]))
    return sst
