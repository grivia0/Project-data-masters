# ==========================================================================
#  Stage 8.2 - compaction, the read path, and the three amplifications
# ==========================================================================
def sst_stream(sst):
    """Tag every row with the SSTable it came from, so the merge can keep the newest."""
    for k, v in sst_rows(sst):
        yield k, sst["seq"], v


def lsm_compact(lsm, take=None):
    """Size-tiered compaction: k-way merge `take` runs of *comparable size* into one new SSTable.

    Bucketing the runs by size tier (floor(log2 rows)) is what stops compaction from
    re-writing one large run every few flushes: a tier only becomes a candidate once it
    holds `take` runs, so each row is rewritten about once per tier - log_k(runs) times.
    The merge itself is a streaming heapq.merge over already-sorted files, so it costs one
    sequential read plus one sequential write, and it is what makes the newest version of a
    key win: on a tie the stream read first (the newest file) is kept.
    """
    take = lsm["compact_at"] if take is None else take
    if len(lsm["files"]) < take:
        return None
    tiers = defaultdict(list)
    for s in lsm["files"]:
        tiers[int(math.floor(math.log2(max(s["n"], 1))))].append(s)
    ready = [t for k, t in sorted(tiers.items()) if len(t) >= take]
    if not ready:                                    # every tier is still too small: wait
        return None
    group = sorted(ready[0], key=lambda s: -s["seq"])[:take]     # the newest `take` of that tier
    streams = [sst_stream(s) for s in group]
    merged, last = [], None
    for k, _, v in heapq.merge(*streams, key=lambda t: t[0]):
        if last is None or k != last:                # equal keys: the first one is the newest
            merged.append((k, v))
            last = k
    lsm["stats"]["bytes_read"] += sum(s["size"] for s in group)
    lsm["seq"] += 1
    sst = sst_write(os.path.join(lsm["dir"], f"sst_{lsm['seq']:05d}.csv"), merged)
    sst["seq"] = lsm["seq"]
    lsm["stats"]["bytes_written"] += sst["size"]
    lsm["stats"]["compactions"] += 1
    for old in group:                                # the merged files are deleted
        os.remove(old["path"])
        lsm["files"].remove(old)
    lsm["files"].append(sst)
    return sst


def lsm_get(lsm, key):
    """Read path: memtable first, then SSTables newest -> oldest, stopping at the first hit.

    Returns (value, work) where work counts the files actually opened, the rows scanned
    and the files skipped by the min/max zone map - that is the read amplification.
    """
    val, steps = skip_search(lsm["mem"], key)
    work = {"files": 0, "rows": steps, "pruned": 0}
    if val is not None:
        return val, work
    for sst in reversed(lsm["files"]):
        if sst["min"] is None or key < sst["min"] or key > sst["max"]:
            work["pruned"] += 1                      # zone map: no I/O at all
            continue
        work["files"] += 1
        val, rows = sst_lookup(sst, key)
        work["rows"] += rows
        if val is not None:
            return val, work
    return None, work


def lsm_logical_bytes(rows):
    """Bytes of one row per key - the size the data would have with no copies at all."""
    return sum(len(f"{k},{v[0]},{v[1]},{v[2]}\n".encode()) for k, v in rows)


def lsm_amplification(lsm, rows):
    """Write, read and space amplification: the three numbers an LSM is judged by."""
    logical = lsm_logical_bytes(rows)
    on_disk = sum(s["size"] for s in lsm["files"])
    st = lsm["stats"]
    return {"files": len(lsm["files"]), "logical": logical, "on_disk": on_disk,
            "write_amp": st["bytes_written"] / logical, "space_amp": on_disk / logical,
            "flushes": st["flushes"], "compactions": st["compactions"],
            "bytes_written": st["bytes_written"], "bytes_read": st["bytes_read"]}


def lsm_cleanup(lsm):
    """Delete the demo files - the notebook keeps the measurements, not the bytes."""
    for sst in lsm["files"]:
        if os.path.exists(sst["path"]):
            os.remove(sst["path"])
    lsm["files"] = []


print("LSM tree ready: skip-list memtable, immutable SSTables (block size "
      f"{SST_BLOCK}), size-tiered compaction, zone maps, and the three amplifications")
