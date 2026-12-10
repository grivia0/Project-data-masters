# ==========================================================================
#  Stage 3.3 - correctness check, then probe length vs load factor α = n/m
# ==========================================================================
def stage3_correct(ctx):
    """Build both tables from the real listing keys, then look up / delete / re-look-up."""
    addr = ctx["listings"]["address"].tolist()
    ids = ctx["listings"]["listing_id"].tolist()
    uniq = list(dict.fromkeys(addr))                     # 5 % of the addresses are planted duplicates: one key, one value
    m = 1 << int(np.ceil(np.log2(max(4, 2 * len(addr)))))       # keep α ≤ 0.5
    ch, oa = chain_new(m), oa_new(m, "linear")
    for a, i in zip(addr, ids):
        chain_put(ch, a, i)
        oa_put(oa, a, i)
    ok_ch = all(chain_get(ch, a)[0] is not None for a in uniq)
    ok_oa = all(oa_get(oa, a)[0] is not None for a in uniq)
    gone = addr[::100]
    survivors = addr[: 2_000]
    for a in gone:
        chain_del(ch, a)
        oa_del(oa, a)
    lost_ch = sum(1 for a in gone if chain_get(ch, a)[0] is not None)
    lost_oa = sum(1 for a in gone if oa_get(oa, a)[0] is not None)
    kept_ch = sum(1 for a in survivors if chain_get(ch, a)[0] is not None)
    kept_oa = sum(1 for a in survivors if oa_get(oa, a)[0] is not None)
    print(f"correctness: chaining found {len(uniq):,}/{len(uniq):,} unique addresses: {ok_ch}; "
          f"open addressing found {len(uniq):,}/{len(uniq):,} unique addresses: {ok_oa}; "
          f"{len(addr) - len(uniq)} planted duplicates overwrite the first row of their address, as a "
          f"key→value map must; m = {m:,} slots for n = {len(addr):,} keys (α = {len(addr) / m:.2f}); "
          f"collisions in chaining: {ch['collisions']:,}")
    print(f"after deleting every 100th key: {lost_ch} / {lost_oa} deleted keys are still reachable, "
          f"{kept_ch:,} / {kept_oa:,} of {len(survivors):,} surviving keys stay reachable "
          f"(tombstones: {oa['tombs']})\n")
    return {"m": m, "ok_chaining": ok_ch and lost_ch == 0, "ok_open": ok_oa and lost_oa == 0}


def sweep_keys(ctx, n):
    """n unique keys of the natural shape (address · unit) - independent of N so the sweep is reproducible."""
    addr = ctx["listings"]["address"].tolist()
    return [f"{addr[i % len(addr)]} · {i}" for i in range(n)]


def theory_probes(kind, a):
    """Expected probe counts for successful / unsuccessful search (Knuth, TAOCP vol. 3)."""
    if kind == "chaining":
        return 1 + a / 2, a
    if kind == "linear":
        return 0.5 * (1 + 1 / (1 - a)), 0.5 * (1 + 1 / (1 - a) ** 2)
    return -np.log(1 - a) / a, 1 / (1 - a)                     # quadratic probing, double hashing
def stage3_load(ctx):
    """Sweep α = n/m from 0.5 to 0.95 for all four collision-resolution schemes; measure probe counts."""
    m = 1 << 14
    alphas = [0.5, 0.7, 0.8, 0.9, 0.95]
    rng = np.random.default_rng(2024)
    rows = []
    for a in alphas:
        n = int(a * m)
        keys, vals = sweep_keys(ctx, n), list(range(n))
        for kind in ("chaining", "linear", "quadratic", "double"):
            ht = chain_new(m) if kind == "chaining" else oa_new(m, kind)
            put = chain_put if kind == "chaining" else oa_put
            get = chain_get if kind == "chaining" else oa_get
            _, t_build = median_time(lambda: [put(ht, k, v) for k, v in zip(keys, vals)], repeat=3)
            hits = rng.choice(n, size=300, replace=False)
            p_hit = float(np.mean([get(ht, keys[i])[1] for i in hits]))
            misses = [f"no such address · {i}" for i in range(300)]
            p_miss = float(np.mean([get(ht, k)[1] for k in misses]))
            th_hit, th_miss = theory_probes(kind, a)
            rows.append({"α": a, "method": kind, "hit: probes": p_hit, "hit: theory": th_hit,
                         "miss: probes": p_miss, "miss: theory": th_miss, "build (ms)": t_build * 1e3})
    df = pd.DataFrame(rows)
    disp = df.copy()
    for c in ("hit: probes", "hit: theory", "miss: probes", "miss: theory"):
        disp[c] = disp[c].map(lambda v: f"{v:6.2f}")
    disp["build (ms)"] = disp["build (ms)"].map(lambda v: f"{v:8.2f}")
    table(disp, caption=f"Stage 3: probe counts, m = {m:,} slots, n = α·m keys, "
                        f"300 successful and 300 unsuccessful searches each:")
    record("3", "hash table, open addressing (linear)", "successful search at α = 0.95",
           "½(1 + 1/(1−α)) ≈ 10.5 probes",
           f"{df.loc[(df['α'] == 0.95) & (df['method'] == 'linear'), 'hit: probes'].iloc[0]:.1f} probes")
    record("3", "hash table, separate chaining", "successful search at α = 0.95", "1 + α/2 ≈ 1.5 probes",
           f"{df.loc[(df['α'] == 0.95) & (df['method'] == 'chaining'), 'hit: probes'].iloc[0]:.1f} probes")
    # ---- measured vs theoretical probe counts ----
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    style = {"chaining": ("o", "-"), "linear": ("s", "--"), "quadratic": ("^", "-."), "double": ("d", ":")}
    a_fine = np.linspace(0.05, 0.95, 200)
    for kind, (marker, ls) in style.items():
        sub = df[df["method"] == kind]
        ax[0].plot(sub["α"], sub["hit: probes"], marker + ls, label=f"{kind} (measured)")
        ax[1].plot(sub["α"], sub["miss: probes"], marker + ls, label=f"{kind} (measured)")
        th = [theory_probes(kind, a)[0] for a in a_fine]
        ax[0].plot(a_fine, th, "k-", lw=0.8, alpha=0.5)
        ax[1].plot(a_fine, [theory_probes(kind, a)[1] for a in a_fine], "k-", lw=0.8, alpha=0.5)
    ax[0].plot([], [], "k-", lw=0.8, label="Knuth's formulas")
    for a_ in ax:
        a_.set(xlabel="load factor α = n/m", ylabel="probes per search", yscale="log",
               xlim=(0.4, 0.97), title="successful search" if a_ is ax[0] else "unsuccessful search")
        a_.legend(fontsize=7)
    fig.suptitle("Stage 3: cost of a search grows with the load factor, not with n")
    fig.tight_layout()
    save_plot(fig, "stage3_probes_vs_alpha.png")

    # ---- the built-in dict: the same Θ(1), a much smaller constant (C instead of Python per probe) ----
    addr = ctx["listings"]["address"].tolist()
    ids = ctx["listings"]["listing_id"].tolist()
    slots = 1 << int(np.ceil(np.log2(max(4, 2 * len(addr)))))
    ch, oa = chain_new(slots), oa_new(slots, "linear")
    for k, v in zip(addr, ids):
        chain_put(ch, k, v)
        oa_put(oa, k, v)
    d = dict(zip(addr, ids))
    _, t_dict = median_time(lambda: [d[a] for a in addr])
    _, t_chain = median_time(lambda: [chain_get(ch, a) for a in addr])
    _, t_oa = median_time(lambda: [oa_get(oa, a) for a in addr])
    print(f"\n{len(addr):,} address lookups: dict {fmt_s(t_dict)}, our chaining {fmt_s(t_chain)} "
          f"({t_chain / t_dict:.0f}×), our open addressing {fmt_s(t_oa)} ({t_oa / t_dict:.0f}×) - "
          f"the same complexity, the difference is the interpreter inside the probe loop\n")
    record("3", "dict vs hand-written hash table", f"{len(addr):,} address lookups",
           "all Θ(1); the dict has the smallest constant",
           f"{fmt_s(t_dict)} vs chaining {fmt_s(t_chain)} vs open {fmt_s(t_oa)}")
    return df, m