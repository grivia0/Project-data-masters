# ==========================================================================
#  Stage 9.1 - hashing, the Bloom filter (blocked listings), the Count-Min sketch
# ==========================================================================
import array                            # packed int32 counters -> the Count-Min memory is honest

MASK64 = (1 << 64) - 1


def mix64(x):
    """splitmix64: one multiplication-heavy mix per key, then all the indices are derived from it.

    A sketch needs hashes that look independent, not cryptographic ones - this mixes an
    integer key into 64 uniformly distributed bits in ~100 ns, which is what makes
    "one hash, k indices" (double hashing) cheap enough to beat a dictionary.
    """
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def bloom_params(n, p):
    """The textbook sizing: m = -n ln p / (ln 2)^2 bits, k = (m/n) ln 2 hash functions."""
    m = int(math.ceil(-n * math.log(p) / (math.log(2) ** 2)))
    k = max(1, int(round(m / n * math.log(2))))
    return m, k


def bloom_new(n, p, seed=SEED):
    """A bit array of m bits (bytearray, so 8 bits per byte) sized for n keys at p false positives."""
    m, k = bloom_params(n, p)
    return {"bits": bytearray((m + 7) // 8), "m": m, "k": k, "n": 0, "seed": seed, "p": p}


def bloom_add(bf, key):
    """Set k bits - derived from ONE 64-bit hash by double hashing: idx_i = h1 + i*h2 (mod m)."""
    h = mix64(key ^ (bf["seed"] * 0x9E3779B97F4A7C15 & MASK64))
    h1, h2, m, bits = h & 0xFFFFFFFF, (h >> 32) | 1, bf["m"], bf["bits"]
    for i in range(bf["k"]):
        j = (h1 + i * h2) % m
        bits[j >> 3] |= 1 << (j & 7)
    bf["n"] += 1


def bloom_has(bf, key):
    """True if all k bits are set. Present keys always answer True (no false negatives)."""
    h = mix64(key ^ (bf["seed"] * 0x9E3779B97F4A7C15 & MASK64))
    h1, h2, m, bits = h & 0xFFFFFFFF, (h >> 32) | 1, bf["m"], bf["bits"]
    for i in range(bf["k"]):
        j = (h1 + i * h2) % m
        if not bits[j >> 3] >> (j & 7) & 1:
            return False
    return True


def bloom_bits_set(bf):
    """How full the filter is (a bit array that is all ones answers True to everything)."""
    return sum(bin(b).count("1") for b in bf["bits"]) / bf["m"]


def cm_new(depth, width):
    """d x w counts of 4 bytes each (array of int32), so the memory is exactly d*w*4 bytes.

    Python ints would be 28 bytes each and would hide the whole point of the sketch.
    """
    return {"d": depth, "w": width, "counts": [array.array("i", bytes(4 * width)) for _ in range(depth)]}


def cm_add(sk, key, delta=1):
    """Increment one counter per row: d hash probes, no key stored anywhere."""
    h = mix64(key)
    h1, h2, w, counts = h & 0xFFFFFFFF, (h >> 32) | 1, sk["w"], sk["counts"]
    for i in range(sk["d"]):
        counts[i][(h1 + i * h2) % w] += delta


def cm_query(sk, key):
    """Return (estimate, per-row estimates); the minimum is the answer - collisions only add."""
    h = mix64(key)
    h1, h2, w, counts = h & 0xFFFFFFFF, (h >> 32) | 1, sk["w"], sk["counts"]
    rows = [counts[i][(h1 + i * h2) % w] for i in range(sk["d"])]
    return min(rows), rows


def cm_bytes(sk):
    """Packed size of the counter matrix."""
    return sk["d"] * sk["w"] * 4


print(f"sketch primitives ready: mix64, bloom_new/add/has, cm_new/add/query "
      f"(one 64-bit hash per key, k indices by double hashing)")
