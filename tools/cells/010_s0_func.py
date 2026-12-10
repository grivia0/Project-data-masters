# ==========================================================================
#  Stage 0 as a function - this is what final() calls for Stages 0-13
# ==========================================================================
def stage0(n=N, seed=SEED, data_dir=DATA_DIR, sample_dir=SAMPLE_DIR, plot_dir=PLOT_DIR,
           write=True, verbose=True):
    """Generate the three CSV files and return the data context."""
    t_start = time.perf_counter()
    n_listings = max(2_000, n // 20)
    n_users = max(1_000, n // 10)
    ls_ = generate_listings(n_listings, seed)
    us_ = generate_users(n_users, seed)
    vw_ = generate_views(n, n_users, n_listings, seed)
    c = make_context(ls_, us_, vw_, data_dir, sample_dir, plot_dir, seed)
    if write:
        for name, frame in (("listings", ls_), ("users", us_), ("views", vw_)):
            c["paths"][name] = save_csv(frame, name, data_dir, sample_dir)
    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"[Stage 0] {len(vw_):,} views, {len(ls_):,} listings, {len(us_):,} users "
              f"generated in {fmt_s(elapsed)}")
    record("0", "CSV data set (3 files)", "generation of the main table",
           "O(N), N = 1 000 000 rows",
           f"{len(vw_):,} rows in {fmt_s(elapsed)}")
    return c


print("stage0() is ready - final() will re-run it with a small N")
