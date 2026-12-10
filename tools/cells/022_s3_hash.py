# ==========================================================================
#  Stage 3.1 - a custom polynomial hash function and its quality
# ==========================================================================
HASH_BASE = 131
HASH_MOD = (1 << 61) - 1          # Mersenne prime: 2^61 - 1
M64 = (1 << 64) - 1


def mix64(h):
    """MurmurHash3 finaliser: spreads the polynomial value over all 64 bits.

    The polynomial alone is concentrated in the low bits (its magnitude grows with the
    length of the key), so `h % m` looks fine but a ring of 2^64 positions would not be
    covered uniformly - see the consistent-hashing experiment below."""
    h = (h ^ (h >> 33)) & M64
    h = (h * 0xFF51AFD7ED558CCD) & M64
    h = (h ^ (h >> 33)) & M64
    h = (h * 0xC4CEB9FE1A85EC53) & M64
    return (h ^ (h >> 33)) & M64


def poly_hash(s, base=HASH_BASE, mod=HASH_MOD):
    """h(s) = s0·b^(L-1) + s1·b^(L-2) + ... + s_(L-1)  (mod p)  - Horner's rule, O(L),
    then one avalanche step so that every bit of the result depends on every character."""
    h = 0
    for ch in s:
        h = (h * base + ord(ch)) % mod
    return mix64(h)


def bad_hash(s):
    """Base b = 1 -> the sum of the character codes: anagrams collide, letters dominate."""
    return sum(ord(c) for c in s)


def py_hash(s):
    """The built-in hash() (SipHash, randomised per process) - used as a reference."""
    return hash(s)


def bucket_stats(hash_fn, keys, m):
    """Distribution of n keys over m buckets: collisions, longest bucket, chi-square vs uniform."""
    counts = [0] * m
    for k in keys:
        counts[hash_fn(k) % m] += 1
    n = len(keys)
    expected = n / m
    chi2 = sum((c - expected) ** 2 for c in counts) / expected
    collisions = n - sum(1 for c in counts if c)      # keys that had to share a bucket
    return {"function": hash_fn.__name__, "buckets used": sum(1 for c in counts if c),
            "collisions": collisions, "longest bucket": max(counts), "chi² (df = m−1)": chi2}


def stage3_hash(ctx):
    """Compare the polynomial hash with sum-of-codes and hash() on the real addresses."""
    keys = ctx["listings"]["address"].tolist()
    m = 4096
    rows = [bucket_stats(f, keys, m) for f in (poly_hash, bad_hash, py_hash)]
    df = pd.DataFrame(rows)
    df["chi² (df = m−1)"] = df["chi² (df = m−1)"].map(lambda v: f"{v:,.0f}")
    table(df, caption=f"Distribution of {len(keys):,} listing addresses over {m} buckets "
                      f"(expected {len(keys) / m:.1f} keys per bucket; a uniform hash gives "
                      f"χ² ≈ m − 1 = {m - 1:,}):")
    record("3", "polynomial hash (b = 131, p = 2⁶¹−1)", "quality of the hash on the listing addresses",
           "uniform: χ² ≈ m − 1",
           f"χ² = {rows[0]['chi² (df = m−1)']:,.0f}, longest bucket {rows[0]['longest bucket']} "
           f"(sum-of-codes: χ² = {rows[1]['chi² (df = m−1)']:,.0f})")

    # ---- why the base matters: with b = 1 two anagrams have the same hash ----
    pairs = [("listed", "idlest"), ("rental", "antler"), ("estate", "teaset")]
    same_bad = sum(1 for a, b in pairs if bad_hash(a) == bad_hash(b))
    same_poly = sum(1 for a, b in pairs if poly_hash(a) == poly_hash(b))
    print(f"anagrams {pairs}: identical with the sum-of-codes hash: {same_bad}/{len(pairs)}, "
          f"with the polynomial hash: {same_poly}/{len(pairs)} - the order of the letters must matter\n")

    # ---- distribution picture for 3 hash functions ----
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for a, f in zip(ax, (poly_hash, bad_hash, py_hash)):
        counts = Counter(f(k) % m for k in keys)
        a.bar(range(m), [counts.get(i, 0) for i in range(m)], width=1.0, color="#3b6ea5")
        a.axhline(len(keys) / m, color="r", ls="--", lw=1, label="expected n/m")
        a.set(title=f.__name__, xlabel="bucket", ylabel="keys")
        a.legend(fontsize=8)
    fig.suptitle("Stage 3: bucket occupancy for three hash functions")
    fig.tight_layout()
    save_plot(fig, "stage3_hash_distribution.png")
    return ctx
