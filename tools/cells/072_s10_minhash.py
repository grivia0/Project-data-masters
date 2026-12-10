# ==========================================================================
#  Stage 10.2 - MinHash + LSH: finding the duplicate ads by hand
# ==========================================================================
# Two listings are the same ad if their descriptions share most of their *shingles* (k consecutive
# words): one changed word breaks k shingles, the rest survive. The exact similarity is
# J(A, B) = |A∩B| / |A∪B|, and computing it for all pairs is Θ(n²) - 1.25 billion comparisons for
# 50 000 listings. MinHash makes it cheap: keep k minima of k different permutations of the
# shingle hashes, and the fraction of positions where two signatures agree is an unbiased estimate
# of J. LSH then makes the search cheap: split each signature into b bands of r rows and only
# compare documents that agree *exactly* inside at least one band.
K_SHINGLE = 3


def hash_word(s):
    """A deterministic 64-bit hash of a string (blake2b, so it survives a kernel restart)."""
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(text, k=K_SHINGLE):
    """The set of k-word shingles of a description, as 64-bit hashes."""
    toks = text.split()
    if not toks:
        return set()
    if len(toks) <= k:
        return {hash_word(text)}
    return {hash_word(" ".join(toks[i:i + k])) for i in range(len(toks) - k + 1)}


def minhash_signatures(sets, k=64, seed=SEED):
    """k min-hashes per set: (docs × k) matrix of uint64.

    One 64-bit shingle hash is enough for all k permutations, because h_a,b(x) = a·x + b (mod 2⁶⁴)
    with a odd is a bijection, so the minimum of a·x + b over a set is as good as the minimum of a
    fresh hash - this is exactly how production MinHash implementations save the k hash passes.
    """
    n, pad = len(sets), np.uint64(2 ** 64 - 1)
    max_len = max((len(s) for s in sets), default=1)
    mat = np.full((n, max_len), pad, dtype=np.uint64)          # padding = "no shingle here"
    for i, s in enumerate(sets):
        if s:
            mat[i, :len(s)] = np.fromiter(s, dtype=np.uint64, count=len(s))
    is_pad = mat == pad
    rng = np.random.default_rng(seed + 110)
    sig = np.empty((n, k), dtype=np.uint64)
    for j in range(k):
        a = np.uint64(int(rng.integers(1, 2 ** 31)) * 2 + 1)     # odd -> gcd(a, 2⁶⁴) = 1
        b = np.uint64(int(rng.integers(0, 2 ** 31)))
        perm = mat * a + b                                      # wraps modulo 2⁶⁴
        perm[is_pad] = pad                                      # padding stays the maximum
        sig[:, j] = perm.min(axis=1)
    return sig


def jaccard(a, b):
    """Exact Jaccard similarity of two shingle sets."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def minhash_jaccard(sig, i, j):
    """The MinHash estimate: the share of signature positions where i and j agree."""
    return float(np.count_nonzero(sig[i] == sig[j]) / sig.shape[1])


def lsh_candidates(sig, bands=16, rows=4):
    """All pairs that agree exactly in at least one band of `rows` rows: the Θ(n) part."""
    cand = set()
    for bi in range(bands):
        buckets = defaultdict(list)
        cols = sig[:, bi * rows:(bi + 1) * rows]
        for doc in range(sig.shape[0]):
            buckets[cols[doc].tobytes()].append(doc)
        for members in buckets.values():
            if len(members) > 1:
                cand.update(itertools.combinations(members, 2))
    return cand


def lsh_prob(j, bands, rows):
    """P(a pair with similarity j becomes a candidate) = 1 - (1 - j^r)^b - the classic S-curve."""
    return 1.0 - (1.0 - j ** rows) ** bands


print(f"MinHash ready: shingles (k={K_SHINGLE}), minhash_signatures, lsh_candidates, lsh_prob")
