# ==========================================================================
#  Stage 10.1 - TF-IDF: what a match is worth
# ==========================================================================
# A term that appears in every description ("room") says nothing about which listing a buyer
# wants; a term that appears in twelve does. IDF turns document frequency into weight, and the
# cosine normalisation stops long descriptions from outscoring short ones just by being long.


def tfidf_idf(idx):
    """Smoothed inverse document frequency, log((N+1)/(df+1)) + 1, for every indexed term."""
    n = idx["n_docs"]
    return {t: math.log((n + 1) / (df + 1)) + 1.0 for t, df in idx["df"].items()}


def tfidf_norms(idx, idf):
    """L2 norm of every document vector, accumulated posting by posting: Θ(postings), once."""
    sq = np.zeros(idx["n_docs"], dtype=float)
    for term, plist in idx["postings"].items():
        w2 = idf[term] ** 2
        for doc, tf in plist:
            sq[doc] += (1.0 + math.log(tf)) ** 2 * w2
    return np.sqrt(sq)


def index_query(idx, idf, norms, query, k=5):
    """AND query, ranked by TF-IDF cosine. Touches only the postings of the query terms.

    The rarest term is read first, so the candidate set starts as small as the corpus allows
    and every further term only filters it - the inverted index never looks at a listing that
    cannot match.
    """
    q_bag = Counter(tokenise(query))
    if not q_bag or any(t not in idx["postings"] for t in q_bag):
        return [], 0                                   # AND semantics: a missing term matches nothing
    order = sorted(q_bag, key=lambda t: len(idx["postings"][t]))
    wq = {t: (1.0 + math.log(c)) * idf[t] for t, c in q_bag.items()}
    q_norm = math.sqrt(sum(w ** 2 for w in wq.values()))
    acc = {}
    for doc, tf in idx["postings"][order[0]]:
        acc[doc] = (1.0 + math.log(tf)) * idf[order[0]] * wq[order[0]]
    for term in order[1:]:
        nxt = {}
        for doc, tf in idx["postings"][term]:
            if doc in acc:                             # membership test = the AND
                nxt[doc] = acc[doc] + (1.0 + math.log(tf)) * idf[term] * wq[term]
        acc = nxt
        if not acc:
            break
    scored = sorted(((s / (norms[doc] * q_norm), doc) for doc, s in acc.items()), reverse=True)
    return scored[:k], len(acc)


def naive_scan(bags, idf, norms, query, k=5):
    """The same ranking without an index: every document is visited, most of them for nothing."""
    q_bag = Counter(tokenise(query))
    if not q_bag or any(t not in idf for t in q_bag):
        return [], 0
    wq = {t: (1.0 + math.log(c)) * idf[t] for t, c in q_bag.items()}
    q_norm = math.sqrt(sum(w ** 2 for w in wq.values()))
    scored = []
    for doc, bag in enumerate(bags):
        if not all(t in bag for t in q_bag):           # the AND, paid for on every document
            continue
        s = 0.0
        for term in q_bag:
            s += (1.0 + math.log(bag[term])) * idf[term] * wq[term]
        scored.append((s / (norms[doc] * q_norm), doc))
    scored.sort(reverse=True)
    return scored[:k], len(scored)


def naive_scan_raw(texts, idf, norms, query, k=5):
    """The worst case: no forward index either, so every description is tokenised again."""
    q_bag = Counter(tokenise(query))
    if not q_bag or any(t not in idf for t in q_bag):
        return [], 0
    wq = {t: (1.0 + math.log(c)) * idf[t] for t, c in q_bag.items()}
    q_norm = math.sqrt(sum(w ** 2 for w in wq.values()))
    scored = []
    for doc, text in enumerate(texts):
        bag = Counter(tokenise(text))
        if not all(t in bag for t in q_bag):
            continue
        s = sum((1.0 + math.log(bag[t])) * idf[t] * wq[t] for t in q_bag)
        scored.append((s / (norms[doc] * q_norm), doc))
    scored.sort(reverse=True)
    return scored[:k], len(scored)


print("TF-IDF ready: tfidf_idf, tfidf_norms, index_query, naive_scan, naive_scan_raw")
