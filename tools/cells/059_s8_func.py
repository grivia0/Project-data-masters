# ==========================================================================
#  Stage 8.6 - the figure, and the stage entry point
# ==========================================================================
def stage8_plot(lsm_res, rc_res):
    """Three panels: the three amplifications, the read path, and the two layouts."""
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.6))
    names = list(lsm_res["amp"])                       # "no compaction", "4-way compaction"
    x = np.arange(len(names))
    w = 0.36

    # ---- panel 1: write amplification, space amplification, and the files left on disk ----
    write_amp = [lsm_res["amp"][n]["write_amp"] for n in names]
    space_amp = [lsm_res["amp"][n]["space_amp"] for n in names]
    ax[0].bar(x - w / 2, write_amp, w, color="tab:blue", label="write amplification")
    ax[0].bar(x + w / 2, space_amp, w, color="tab:orange", label="space amplification")
    for xi, (wa, sa) in enumerate(zip(write_amp, space_amp)):
        ax[0].text(xi - w / 2, wa, f"{wa:.2f}×", ha="center", va="bottom", fontsize=8)
        ax[0].text(xi + w / 2, sa, f"{sa:.2f}×", ha="center", va="bottom", fontsize=8)
    ax[0].axhline(1.0, color="0.3", lw=0.9, ls="--", label="no copies (1×)")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{n}\n{lsm_res['amp'][n]['files']} SSTables" for n in names], fontsize=8)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("bytes ÷ logical bytes (log)")
    ax[0].set_title(f"write vs space amplification\n{lsm_res['n_stored']:,} rows + {lsm_res['updates']:,} edits")
    ax[0].legend(fontsize=7.5)

    # ---- panel 2: what a lookup costs ----
    hit = [lsm_res["hit"][n][0] for n in names]
    miss = [lsm_res["miss"][n][0] for n in names]
    rows_miss = [lsm_res["miss"][n][1] for n in names]
    ax[1].bar(x - w / 2, hit, w, color="tab:green", label="SSTables opened, hit")
    ax[1].bar(x + w / 2, miss, w, color="tab:red", label="SSTables opened, miss")
    for xi, (h, m) in enumerate(zip(hit, miss)):
        ax[1].text(xi - w / 2, h, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
        ax[1].text(xi + w / 2, m, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    ax[1].plot(x, rows_miss, "k^--", lw=1.1, ms=6, label="rows scanned, miss")
    for xi, r in enumerate(rows_miss):
        ax[1].text(xi, r, f"{r:.0f}", ha="center", va="bottom", fontsize=8, color="0.2")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("per lookup (log)")
    ax[1].set_title(f"read amplification, {lsm_res['n_probe']} hits + {lsm_res['n_missing']} misses\n"
                    f"block size {SST_BLOCK} rows, zone maps prune whole files")
    ax[1].legend(fontsize=7.5)

    # ---- panel 3: the same rows as a row store and as a column store ----
    labels = ["point read\n(µs)", "scan, NumPy\n(ms)", "scan, pure Py\n(ms)"]
    row_vals = [rc_res["row_get"], rc_res["row_scan"], rc_res["row_scan"]]
    col_vals = [rc_res["col_get"], rc_res["col_scan_np"], rc_res["col_scan_py"]]
    x3 = np.arange(len(labels))
    ax[2].bar(x3 - w / 2, row_vals, w, color="tab:purple", label="row store (list of dicts)")
    ax[2].bar(x3 + w / 2, col_vals, w, color="tab:cyan", label="column store")
    for xi, (rv, cv) in enumerate(zip(row_vals, col_vals)):
        ax[2].text(xi - w / 2, rv, f"{rv:,.2f}", ha="center", va="bottom", fontsize=8)
        ax[2].text(xi + w / 2, cv, f"{cv:,.2f}", ha="center", va="bottom", fontsize=8)
    ax[2].set_xticks(x3)
    ax[2].set_xticklabels(labels, fontsize=8)
    ax[2].set_yscale("log")
    ax[2].set_ylabel("time (log)")
    ax[2].set_title(f"{rc_res['n']:,} listings, 16 columns\n"
                    f"OLTP wins on rows, OLAP wins on columns")
    ax[2].legend(fontsize=7.5)
    fig.tight_layout()
    save_plot(fig, "stage8_storage.png")


def stage8(ctx):
    """Stage 8: build the LSM tree, measure the three amplifications, then rows against columns."""
    lsm_res = stage8_lsm(ctx)
    rc_res = stage8_rowcol(ctx)
    stage8_plot(lsm_res, rc_res)
    ctx["store"] = {"lsm": lsm_res["lsm"]["compact"], "row": rc_res["stores"]["row"],
                    "col": rc_res["stores"]["col"], "amp": lsm_res["amp"],
                    "row_get": rc_res["row_get"], "col_get": rc_res["col_get"],
                    "row_scan": rc_res["row_scan"], "col_scan": rc_res["col_scan_np"]}
    return ctx


ctx = stage8(ctx)
