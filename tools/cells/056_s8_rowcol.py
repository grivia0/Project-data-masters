# ==========================================================================
#  Stage 8.3 - row store versus column store: the same listings, two layouts
# ==========================================================================
def row_store(df):
    """OLTP layout: a list of dicts, the row that a portal reads and writes whole."""
    cols = list(df.columns)
    return {"layout": "row", "cols": cols,
            "rows": [dict(zip(cols, rec)) for rec in df.itertuples(index=False, name=None)],
            "index": {lid: i for i, lid in enumerate(df["listing_id"].to_numpy())}}


def col_store(df, use_numpy=True, code_maps=None):
    """OLAP layout: one array per column, and every string column is dictionary-encoded.

    That second half is what a real column store does before it compresses anything:
    one `int32` code per row plus the dictionary of distinct values. The codes are what
    makes the scan cheap - comparing integers instead of hashing strings.
    """
    code_maps = code_maps or {}
    data, dicts = {}, {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_string_dtype(s):           # string column -> codes + dictionary
            if c in code_maps:                       # a fixed dictionary (district names, in order)
                cm = code_maps[c]
                codes = np.array([cm[v] for v in s.to_numpy()], dtype=np.int32)
                uniq = [None] * len(cm)
                for name, code in cm.items():
                    uniq[code] = name
            else:
                uniq, codes = np.unique(s.to_numpy(), return_inverse=True)
                codes = codes.astype(np.int32)
            dicts[c] = list(uniq)
            data[c] = codes if use_numpy else codes.tolist()
        else:                                        # numeric column -> the values themselves
            vals = s.to_numpy()
            data[c] = vals if use_numpy else vals.tolist()
    return {"layout": "column (numpy)" if use_numpy else "column (python lists)",
            "cols": list(df.columns), "data": data, "dicts": dicts,
            "index": {lid: i for i, lid in enumerate(df["listing_id"].to_numpy())}}


def row_get(store, lid):
    """OLTP point read: one dictionary lookup of the row index, then the whole row."""
    r = store["rows"][store["index"][lid]]
    return r["price"], r["area"], r["district"]


def col_get(store, lid):
    """The same point read on columns: every column has to be touched separately, and the
    string column has to be decoded from its code."""
    i = store["index"][lid]
    d = store["data"]
    return d["price"][i], d["area"][i], store["dicts"]["district"][d["district"][i]]


def row_scan_avg_price(store, district_codes, n_districts):
    """OLAP query on rows: iterate the dicts and hash every column name again and again."""
    total, count = [0.0] * n_districts, [0] * n_districts
    for r in store["rows"]:
        d = district_codes[r["district"]]
        total[d] += r["price"]
        count[d] += 1
    return [t / c if c else 0.0 for t, c in zip(total, count)], count


def col_scan_avg_price(store, n_districts):
    """The same query on columns: two columns are read, the rest of the row never exists.

    `district` is already an int32 code array and `price` a float array, so this is two
    vectorised passes and no Python loop at all.
    """
    code = np.asarray(store["data"]["district"])
    price = np.asarray(store["data"]["price"], dtype=float)
    count = np.bincount(code, minlength=n_districts)
    total = np.bincount(code, weights=price, minlength=n_districts)
    return (total / np.maximum(count, 1)).tolist(), count.tolist()


def col_scan_avg_price_py(store, n_districts):
    """The same query without NumPy: two flat lists to walk instead of a list of dicts."""
    codes, price = store["data"]["district"], store["data"]["price"]
    total, count = [0.0] * n_districts, [0] * n_districts
    for c, p in zip(codes, price):
        total[c] += p
        count[c] += 1
    return [t / c if c else 0.0 for t, c in zip(total, count)], count


def column_encoded_bytes(values):
    """Dictionary encoding: store each distinct value once + one small integer per row."""
    codes, uniq = {}, []
    for v in values:
        if v not in codes:
            codes[v] = len(uniq)
            uniq.append(v)
    idx = np.array([codes[v] for v in values], dtype=np.int32)
    return idx.nbytes + sum(len(u.encode()) + 1 for u in uniq), len(uniq)


print("row store / column store ready: point reads (OLTP) and full scans (OLAP) on the same rows")
