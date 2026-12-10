# ==========================================================================
#  Stage 9.7 - the figure: four sketches, four error models
# ==========================================================================
def stage9_plot(bloom, cm, hll, win):
    """Bloom rate against its design target, Count-Min scatter, HLL error against 1.04/sqrt(m), trending."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    sw = bloom["sweep"]
    ax[0, 0].loglog(sw.index, sw["false positives"], "o-", label="measured")
    ax[0, 0].loglog(sw.index, sw["theory"], "k--", lw=0.9, label=r"theory $(1-e^{-kn/m})^k$")
    ax[0, 0].loglog(sw.index, sw.index, ":", color="0.6", lw=0.9, label="y = p (the design target)")
    ax[0, 0].set_xlabel("designed false-positive rate p")
    ax[0, 0].set_ylabel("measured false-positive rate")
    ax[0, 0].set_title(f"Bloom filter, {bloom['n_blocked']:,} blocked ids\n"
                       f"{bloom['m'] / bloom['n_blocked']:.1f} bits per key, k = {bloom['k']}, "
                       f"{bloom['bytes'] / 1024:.1f} KB")
    ax[0, 0].legend(fontsize=8)

    true = np.array([cm["exact_l"].get(k, 0) for k in cm["est_l"]], dtype=float)
    est = np.array([cm["est_l"][k] for k in cm["est_l"]], dtype=float)
    keep = true > 0
    ax[0, 1].semilogx(true[keep], (est - true)[keep], ".", ms=3, alpha=0.35,
                      label="over-estimate of one listing")
    ax[0, 1].axhline(0, color="k", lw=0.9, label="exact (the sketch never goes below)")
    ax[0, 1].axhline(cm["bound"], color="tab:red", ls="--", lw=0.9, label=f"ε·N = {cm['bound']:.0f}")
    ax[0, 1].set_xlabel("exact view count (log scale)")
    ax[0, 1].set_ylabel("estimate − exact")
    ax[0, 1].set_title(f"Count-Min, {cm['n_distinct_l']:,} listings, 4x8192 counters\n"
                       f"max over-estimate +{cm['abs_err'].max():.0f} of {cm['bound']:.0f} allowed")
    ax[0, 1].legend(fontsize=8, loc="upper left")

    hw = hll["sweep"]
    ax[1, 0].semilogx(hw["registers"], np.abs(hw["error %"]), "o-", label="measured |error|")
    ax[1, 0].semilogx(hw["registers"], hw["theory σ %"], "k--", lw=0.9, label=r"$1.04/\sqrt{m}$")
    ax[1, 0].semilogx(hw["registers"], 2 * hw["theory σ %"], ":", color="0.6", lw=0.9, label=r"$2\sigma$")
    ax[1, 0].set_xlabel("registers m (log scale)")
    ax[1, 0].set_ylabel("relative error, %")
    ax[1, 0].set_title(f"HyperLogLog: {hll['estimate']:,.0f} distinct buyers against {hll['exact']:,}\n"
                       f"{hll['err']:+.2%} error, {hll['mem_set'] / hll['mem_hll']:.0f}x less memory "
                       f"than the set")
    ax[1, 0].legend(fontsize=8)

    top10 = [k for k, _ in top_k(win["live"], 10)]
    x = np.arange(len(top10))
    ax[1, 1].bar(x - 0.2, [win["live"][k] for k in top10], 0.4, label="exact window")
    ax[1, 1].bar(x + 0.2, [win["cm_est"].get(k, 0) for k in top10], 0.4,
                 label=f"Count-Min window ({win['cm_mem'] / 1024:.0f} KB)")
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels([f"{k}" for k in top10], fontsize=7, rotation=45)
    ax[1, 1].set_xlabel("listing id")
    ax[1, 1].set_ylabel("views in the last 6 hours")
    ax[1, 1].set_title("trending listings at the end of the stream\n"
                       f"incremental = recompute exactly: {win['same']}")
    ax[1, 1].legend(fontsize=8)

    fig.tight_layout()
    save_plot(fig, "stage9_sketches.png")


def stage9(ctx):
    """Stage 9: four sketches over the view stream, each one measured against its own guarantee."""
    bloom = stage9_bloom(ctx)
    cm = stage9_cm(ctx)
    hll = stage9_hll(ctx)
    win = stage9_window(ctx)
    stage9_plot(bloom, cm, hll, win)
    ctx["sketches"] = {
        "bloom": {"fp": bloom["fp"], "bytes": bloom["bytes"], "set_bytes": bloom["set_bytes"],
                  "bits_per_key": bloom["m"] / bloom["n_blocked"], "k": bloom["k"]},
        "cm": {"bytes": cm["cm_l"], "exact_bytes": cm["mem_l"], "max_over": float(cm["abs_err"].max()),
               "bound": cm["bound"], "top10_kept": len(set(cm["top_true"]) & set(cm["top_est"]))},
        "hll": {"estimate": hll["estimate"], "exact": hll["exact"], "err": hll["err"],
                "bytes": hll["mem_hll"], "set_bytes": hll["mem_set"]},
        "window": {"t_inc": win["t_inc"], "t_naive": win["t_naive"], "same": win["same"],
                   "top": win["top"], "cm_mem": win["cm_mem"], "n_live": win["n_live"]},
    }
    return ctx


ctx = stage9(ctx)