# ==========================================================================
#  Stage 0.3 - write the CSV files, keep the first 1 000 rows as a sample
# ==========================================================================
def save_csv(frame, name, data_dir=DATA_DIR, sample_dir=SAMPLE_DIR, sample_rows=1000):
    """Write data/<name>.csv (full size) and data_sample/<name>.csv (first rows, submitted)."""
    path = os.path.join(data_dir, f"{name}.csv")
    frame.to_csv(path, index=False)
    if sample_dir:
        os.makedirs(sample_dir, exist_ok=True)
        frame.head(sample_rows).to_csv(os.path.join(sample_dir, f"{name}.csv"), index=False)
    return path


def make_context(listings_df, users_df, views_df, data_dir=DATA_DIR, sample_dir=SAMPLE_DIR,
                 plot_dir=PLOT_DIR, seed=SEED):
    """The data context that is handed from stage to stage."""
    districts = listings_df["district"].to_numpy(dtype=object)
    return {"n": len(views_df), "seed": seed,
            "n_listings": len(listings_df), "n_users": len(users_df),
            "listings": listings_df, "users": users_df, "views": views_df,
            "listing_ids": listings_df["listing_id"].to_numpy(),
            "district_of_listing": districts,
            "price_of_listing": listings_df["price"].to_numpy(dtype=float),
            "data_dir": data_dir, "sample_dir": sample_dir, "plot_dir": plot_dir,
            "paths": {}}


t0 = time.perf_counter()
paths = {name: save_csv(frame, name) for name, frame in
         (("listings", listings), ("users", users), ("views", views))}
t_write = time.perf_counter() - t0

ctx = make_context(listings, users, views)
ctx["paths"] = paths

sizes = pd.DataFrame({
    "file": [os.path.basename(p) for p in paths.values()],
    "rows": [len(listings), len(users), len(views)],
    "size": [human(os.path.getsize(p)) for p in paths.values()],
})
table(sizes, caption=f"Stage 0: 3 CSV files written in {fmt_s(t_write)} "
                     f"(samples with the first 1 000 rows are in {SAMPLE_DIR}/)")
record("0", "CSV data set (3 files)", "generation of the main table",
       "O(N), N = 1 000 000 rows",
       f"{len(views):,} view rows + {len(listings):,} listings + {len(users):,} users, "
       f"{fmt_s(t_write)} to write")
