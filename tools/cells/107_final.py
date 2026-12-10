# ==========================================================================
#  final() - Stages 0-13 on a small data set, then the summary table
# ==========================================================================
def final(n=100_000, quiet=True, reuse_figures=False, verbose=True):
    """Re-run Stages 0-13 on `n` view rows and print one row per structure: theory against measurement.

    The run is deliberately small - the point is that every stage still produces its numbers, not that the
    numbers are the ones in plots/. Figures of this pass go to `plots/_final/` unless `reuse_figures` is set,
    so the figures measured at the full N in plots/ are never overwritten by a demo run.
    Nothing is written to data/: the CSVs on disk stay the full-size ones.
    """
    global N, RESULTS, PLOT_DIR
    N_backup, PLOT_backup = N, PLOT_DIR
    RESULTS = []                                         # the table describes this run, not the whole notebook
    if not reuse_figures:
        PLOT_DIR = os.path.join(PLOT_backup, "_final")
        os.makedirs(PLOT_DIR, exist_ok=True)
    N = n                                                # cap() scales every stage against this
    t0 = time.perf_counter()
    sink = open(os.devnull, "w") if quiet else None
    stdout_backup = sys.stdout
    try:
        if quiet:
            sys.stdout = sink
        c = stage0(n=n, write=False, verbose=not quiet)
        for stage_id, fn in (("1", stage1), ("2", stage2), ("3", stage3), ("4", stage4), ("5", stage5),
                             ("6", stage6), ("7", stage7), ("8", stage8), ("9", stage9), ("10", stage10),
                             ("11", stage11), ("12", stage12), ("13", stage13)):
            t_s = time.perf_counter()
            c = fn(c)
            if verbose and not quiet:
                print(f"[final] stage {stage_id} done in {fmt_s(time.perf_counter() - t_s)}")
    finally:
        sys.stdout = stdout_backup
        if sink is not None:
            sink.close()
        N, PLOT_DIR = N_backup, PLOT_backup
    elapsed = time.perf_counter() - t0

    df = summary_table()
    assert len(df) >= 40, f"only {len(df)} measurements were recorded"
    print(f"final(): Stages 0-13 re-ran on {n:,} view rows in {fmt_s(elapsed)} and recorded "
          f"{len(df)} measurements across {df['Stage'].nunique()} stages\n")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120,
                           "display.float_format", lambda v: f"{v:,.4f}"):
        print(df.to_string(index=False))
    print(f"\nevery row is theory against measurement on the same data: the Θ column is what the structure "
          f"should cost, the measured column is what it did cost on this machine. "
          f"{len(df)} rows, {df['Stage'].nunique()} stages, no result quoted without the run that produced it.")
    return df


summary = final()
