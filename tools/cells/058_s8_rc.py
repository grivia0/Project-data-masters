# ==========================================================================
#  Stage 8.5 - row store vs column store: same rows, two layouts, two queries
# ==========================================================================
def stage8_rowcol(ctx):
    """The same listings as a row store and as a column store: point reads and full scans.
    """
    n_rc = cap(30_000, floor=500)
    dist_codes = {name: i for i, name in enumerate(DISTRICT_NAMES)}
    rc_df = ctx["listings"].head(n_rc).reset_index(drop=True)
    n_rc = len(rc_df)                                   # the data set may be smaller than the cap
    row_st = row_store(rc_df)
    col_np = col_store(rc_df, code_maps={"district": dist_codes})
    col_py = col_store(rc_df, use_numpy=False, code_maps={"district": dist_codes})

    rc_ids = [int(k) for k in np.random.default_rng(SEED + 92).choice(rc_df["listing_id"].to_numpy(),
                                                                      size=min(2_000, n_rc))]
    _, t_row_get = timed(lambda: [row_get(row_st, k) for k in rc_ids], repeat=1)
    _, t_col_get = timed(lambda: [col_get(col_np, k) for k in rc_ids], repeat=1)
    n_scan = cap(5, floor=2)
    row_avg, row_cnt = row_scan_avg_price(row_st, dist_codes, len(DISTRICT_NAMES))
    _, t_row_scan = timed(lambda: row_scan_avg_price(row_st, dist_codes, len(DISTRICT_NAMES)),
                          repeat=n_scan)
    _, t_colp_scan = timed(lambda: col_scan_avg_price_py(col_py, len(DISTRICT_NAMES)), repeat=n_scan)
    col_avg, col_cnt = timed(lambda: col_scan_avg_price(col_np, len(DISTRICT_NAMES)), repeat=n_scan)[0]
    _, t_coln_scan = timed(lambda: col_scan_avg_price(col_np, len(DISTRICT_NAMES)), repeat=n_scan)
    per_read, per_scan = 1e6 / len(rc_ids), 1e3
    scan_ok = np.allclose(row_avg, col_avg) and row_cnt == col_cnt

    rc_mem = {"row store (list of dicts)": size_of(row_st["rows"]),
              "column store (python lists)": size_of({"d": col_py["data"], "x": col_py["dicts"]}),
              "column store (numpy)": size_of({"d": col_np["data"], "x": col_np["dicts"]})}
    mem_df = pd.DataFrame({"memory": {k: human(v) for k, v in rc_mem.items()},
                           "bytes per row": {k: v / n_rc for k, v in rc_mem.items()}})
    table(mem_df.round(1), index=True, caption=f"Stage 8: the same {n_rc:,} listings in three layouts:")

    rc_df_tbl = pd.DataFrame({
        f"OLTP: {len(rc_ids):,} point reads (µs/read)": {"row store": t_row_get * per_read,
                                                         "column store (numpy)": t_col_get * per_read},
        "OLAP: avg price per district (ms)": {"row store": t_row_scan * per_scan,
                                              "column store (numpy)": t_coln_scan * per_scan},
    })
    py_tbl = pd.DataFrame({"OLAP: avg price per district, lists only (ms)":
                           {"row store": t_row_scan * per_scan,
                            "column store (python lists)": t_colp_scan * per_scan}})
    table(rc_df_tbl.round(3), index=True, caption="Stage 8: the same two queries on the same rows:")
    table(py_tbl.round(3), index=True,
          caption="Stage 8: the same scan without NumPy - the layout effect alone:")

    # ---- dictionary encoding: the same district column, stored two ways (serialised bytes) ----
    district_vals = list(rc_df["district"])
    enc_bytes, n_uniq = column_encoded_bytes(district_vals)
    raw_bytes = sum(len(v.encode()) + 1 for v in district_vals)
    print(f"the layouts hold the same rows: {human(rc_mem['row store (list of dicts)'])} as a list of dicts, "
          f"{human(rc_mem['column store (python lists)'])} as columns of lists and "
          f"{human(rc_mem['column store (numpy)'])} as NumPy arrays with dictionary-encoded strings - the "
          f"dicts repeat the {len(rc_df.columns)} column names in every row, the coded columns do not. "
          f"Point reads are where the row store wins: {t_row_get * per_read:.2f} µs against "
          f"{t_col_get * per_read:.2f} µs ({t_col_get / t_row_get:.2f}× slower), because a column store has "
          f"to touch {len(rc_df.columns)} separate arrays and decode a code to rebuild one row. Scans are "
          f"where the column store wins, and the pure-Python comparison separates the two reasons: flat lists "
          f"instead of dicts give {t_row_scan / t_colp_scan:.2f}× ({t_row_scan * per_scan:.2f} ms against "
          f"{t_colp_scan * per_scan:.2f} ms), and vectorisation adds the rest - "
          f"{t_row_scan / t_coln_scan:.1f}× in total. Both scans return the same averages: {scan_ok}\n")
    record("8", "row store vs column store", f"{n_rc:,} listings, {len(rc_df.columns)} columns",
           "row = Θ(columns) per point read; column = Θ(rows) per scanned column",
           f"OLTP {t_row_get * per_read:.2f} µs vs {t_col_get * per_read:.2f} µs; "
           f"OLAP {t_row_scan * per_scan:.2f} ms vs {t_coln_scan * per_scan:.2f} ms "
           f"({t_row_scan / t_coln_scan:.0f}×)")
    record("8", "column memory", "16 columns",
           "dictionary encoding: distinct values + n·int32",
           f"{human(rc_mem['row store (list of dicts)'])} row / {human(rc_mem['column store (numpy)'])} "
           f"columnar; district column {human(raw_bytes)} -> {human(enc_bytes)} "
           f"({raw_bytes / enc_bytes:.1f}× smaller)")

    return {"n": n_rc, "mem": rc_mem, "stores": {"row": row_st, "col": col_np},
            "n_probe": len(rc_ids), "row_get": t_row_get * per_read, "col_get": t_col_get * per_read,
            "row_scan": t_row_scan * per_scan, "col_scan_py": t_colp_scan * per_scan,
            "col_scan_np": t_coln_scan * per_scan, "enc": (raw_bytes, enc_bytes, n_uniq),
            "scan_ok": scan_ok, "avg_row": row_avg}
