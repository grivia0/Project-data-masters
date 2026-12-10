# ==========================================================================
#  Stage 10.1 - the inverted index: from "scan every listing" to "read only the matches"
# ==========================================================================
# A forward index is what the CSV already is: one row per listing, the words inside it.
# Answering "which listings mention a lift" from it means reading all 50 000 descriptions.
# An inverted index turns the map around: term -> the list of documents that contain it.
STOPWORDS = set()          # this corpus is built from content words only; kept for other texts


def tokenise(text, stop=STOPWORDS, min_len=2):
    """Lower-case a text, split it into words by hand, drop stopwords and one-letter tokens."""
    words, word = [], []
    for ch in text.lower():
        if ch.isalpha() or ch == "'":
            word.append(ch)
        elif word:
            words.append("".join(word))
            word = []
    if word:
        words.append("".join(word))
    return [w for w in words if len(w) >= min_len and w not in stop]


def index_build(texts, ids=None):
    """Build an inverted index: term -> [(doc, tf), ...] sorted by doc. Θ(tokens)."""
    postings, lengths = defaultdict(list), []
    for doc, text in enumerate(texts):
        bag = Counter(tokenise(text))
        lengths.append(sum(bag.values()))
        for term, tf in bag.items():
            postings[term].append((doc, tf))
    return {"postings": dict(postings), "n_docs": len(texts), "n_tokens": int(sum(lengths)),
            "ids": ids, "df": {t: len(p) for t, p in postings.items()}}


def index_info(idx):
    """Size of the index in postings, terms and bytes, and the most / least frequent terms."""
    df = idx["df"]
    by_df = sorted(df.items(), key=lambda kv: -kv[1])
    return {"terms": len(df), "postings": int(sum(df.values())), "n_docs": idx["n_docs"],
            "n_tokens": idx["n_tokens"], "tokens_per_doc": idx["n_tokens"] / max(idx["n_docs"], 1),
            "bytes": size_of(idx["postings"]), "avg_postings": float(np.mean(list(df.values()))),
            "most common": by_df[:5], "rarest": by_df[-5:][::-1]}


print(f"text index ready: tokenise, index_build, index_info "
      f"({len(VOCAB)} words in the vocabulary, so every term is a content word)")
