# ==========================================================================
#  Stage 9.2 - HyperLogLog (distinct buyers) and the sliding window (trending now)
# ==========================================================================
def hll_new(p):
    """m = 2^p registers of one byte each (a real implementation packs 6 bits per register)."""
    return {"p": p, "m": 1 << p, "reg": bytearray(1 << p), "n": 0}


def hll_add(hll, key):
    """Keep, per register, the longest run of leading zeros seen among the remaining bits."""
    p, reg = hll["p"], hll["reg"]
    h = mix64(key ^ (SEED * 0x9E3779B97F4A7C15 & MASK64))
    j = h >> (64 - p)                                 # the first p bits pick the register
    rest = h & ((1 << (64 - p)) - 1)                  # the other 64-p bits are the pattern
    r = (64 - p) - rest.bit_length() + 1              # 1 + number of leading zeros (rest == 0 -> 65-p)
    if r > reg[j]:
        reg[j] = r
    hll["n"] += 1


def hll_count(hll):
    """Harmonic-mean estimate, with linear counting at the small end and the 2^64 correction at the top."""
    m, reg = hll["m"], hll["reg"]
    alpha = (0.673 if m == 16 else 0.697 if m == 32 else 0.709 if m == 64
             else 0.7213 / (1 + 1.079 / m))
    est = alpha * m * m / sum(2.0 ** -r for r in reg)
    zeros = reg.count(0)
    if est <= 2.5 * m and zeros:
        return m * math.log(m / zeros)                # linear counting: count empty registers
    if est > 2 ** 64 / 30:
        return -2 ** 64 * math.log(1 - est / 2 ** 64)
    return est


def window_incremental(times, keys, width, checkpoints):
    """One pass over an event stream ordered by time: deque + live counts, snapshot at checkpoints.

    Each event enters once and leaves once, so the whole stream costs Θ(n) whatever the window
    width - and a trend query costs Θ(k log k) (sort the top-k of the live dictionary), not Θ(window).
    """
    live, q, snaps = {}, deque(), []
    cps = set(checkpoints)
    for i in range(len(times)):
        t, k = times[i], keys[i]
        q.append((t, k))
        live[k] = live.get(k, 0) + 1
        lo = t - width
        while q[0][0] < lo:                           # expire everything outside the window
            _, kk = q.popleft()
            c = live[kk] - 1
            if c:
                live[kk] = c
            else:
                del live[kk]
        if i in cps:
            snaps.append(dict(live))
    return snaps


def window_recompute(times, keys, width, idx):
    """The naive query: count the window from scratch, Θ(window) per snapshot."""
    lo = int(np.searchsorted(times, times[idx] - width, side="left"))
    return dict(Counter(keys[lo:idx + 1].tolist()))


def top_k(counts, k=5):
    """Trending list: the k keys with the highest counts (ties broken by the key, so runs compare)."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def window_cm_run(times, keys, width, bucket_len, depth=4, width_cm=2048):
    """Bounded-memory trending window: one Count-Min sketch per time bucket, dropped on expiry.

    Memory is nb * depth * width_cm * 4 bytes no matter how many distinct listings the window holds;
    the price is that a count can only be over-estimated (Stage 9.2's trade-off, now with expiry).
    """
    buckets, t0 = deque(), int(times[0])
    for i in range(len(times)):
        t, k = int(times[i]), int(keys[i])
        idx = (t - t0) // bucket_len
        if not buckets or buckets[-1][0] != idx:
            buckets.append((idx, cm_new(depth, width_cm)))
        cm_add(buckets[-1][1], k)
        while buckets[0][0] < idx - width // bucket_len:
            buckets.popleft()
    return buckets


def window_cm_estimate(buckets, key):
    """Sum the per-bucket estimates of a key = its count in the window, rounded up by collisions."""
    return sum(cm_query(sk, key)[0] for _, sk in buckets)


print(f"HLL and window ready: hll_new/add/count, window_incremental, window_recompute, window_cm_run "
      f"({1 << 10:,} registers = {1 << 10:,} bytes at p=10)")