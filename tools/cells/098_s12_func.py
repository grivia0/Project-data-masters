# ==========================================================================
#  Stage 12.5 - the figure: does the rule hold, and what does it cost to be exact?
# ==========================================================================
def stage12_plot(sched, knap, alloc, route):
    """Scheduling counts, the granularity trade, the LP bound across budgets, and the TSP gaps."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))

    # ---- (0,0) three rules, one calendar: optimal on count, not on value ----
    s = sched["sched"]
    y = np.arange(len(s))
    ax[0, 0].barh(y, s["appointments"], color=["tab:gray", "tab:orange", "tab:green", "tab:blue"], height=0.6)
    ax[0, 0].set_yticks(y)
    ax[0, 0].set_yticklabels([t.replace(", ", ",\n") for t in s.index], fontsize=8)
    for i, (cnt, val) in enumerate(zip(s["appointments"], s["value"])):
        ax[0, 0].text(cnt, i, f" {cnt} appointments, {val:,.0f}k value", va="center", fontsize=8)
    ax[0, 0].set_xlim(0, s["appointments"].max() * 1.9)
    ax[0, 0].set_xlabel("appointments booked in the ten days")
    ax[0, 0].set_title(f"Scheduling {sched['n']} viewings: earliest-finish greedy takes the most\n"
                       f"the DP takes the most value - the exchange argument, measured")

    # ---- (0,1) the granularity trade of a pseudo-polynomial DP ----
    g = knap["gran"]
    ax[0, 1].semilogx(g.index, g["value"], "o-", color="tab:blue", label="value of the packed plan")
    ax[0, 1].set_xlabel("weight granularity (kilos)")
    ax[0, 1].set_ylabel("utility of the chosen pieces", color="tab:blue")
    ax2 = ax[0, 1].twinx()
    ax2.semilogx(g.index, 100 * g["loss vs exact"], "s--", color="tab:red", label="loss vs exact, %")
    ax2.set_ylabel("loss against the exact DP, %", color="tab:red")
    ax[0, 1].set_title(f"Knapsack, {len(knap['items'])} pieces, capacity {knap['capacity']:,.0f}\n"
                       f"coarser weights → smaller Θ(n·W) table, a measurable loss")
    ax[0, 1].legend(fontsize=8, loc="lower left")
    ax2.legend(fontsize=8, loc="lower right")

    # ---- (1,0) the LP is a bound, and the bound is tight ----
    sw = alloc["sweep"]
    ax[1, 0].plot(sw.index, sw["LP"], "o-", color="tab:blue", label="LP relaxation (upper bound)")
    ax[1, 0].plot(sw.index, sw["integer"], "s-", color="tab:green", label="exact integer plan (DP)")
    ax[1, 0].plot(sw.index, sw["greedy"], "^--", color="tab:orange", label="greedy by views per dollar")
    ax[1, 0].axvline(alloc["budget"], color="0.6", ls=":", lw=1)
    ax[1, 0].set_xlabel("budget")
    ax[1, 0].set_ylabel("predicted views")
    ax[1, 0].set_title(f"Media plan over {len(alloc['districts'])} districts: the relaxation is "
                       f"{alloc['lp']['value'] / alloc['int']['value'] - 1:.2%} above the integer optimum\n"
                       f"shadow price of the budget: {alloc['shadow']:.3f} views per unit")
    ax[1, 0].legend(fontsize=8)

    # ---- (1,1) how far the heuristics are from provable ----
    e, lg = route["exact"], route["large"]
    ax[1, 1].plot(e.index, 100 * e["NN gap"], "o-", color="tab:orange", label="nearest neighbour, vs exact")
    ax[1, 1].plot(e.index, 100 * e["2-opt gap"], "s-", color="tab:green", label="NN + 2-opt, vs exact")
    ax[1, 1].plot(e.index, 100 * e["random gap"], "^--", color="0.45", label="2-opt from a random order, vs exact")
    big_x = [len(e) + 1] + list(lg.index)
    big_nn = [100 * e["NN gap"].iloc[-1]] + list(100 * lg["NN over 1-tree"])
    big_2o = [100 * e["2-opt gap"].iloc[-1]] + list(100 * lg["2-opt over 1-tree"])
    ax[1, 1].plot(big_x, big_nn, "o:", color="tab:orange", label="nearest neighbour, vs 1-tree bound")
    ax[1, 1].plot(big_x, big_2o, "s:", color="tab:green", label="2-opt (best of 3 starts), vs 1-tree bound")
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_xlabel("stops on the tour (log scale)")
    ax[1, 1].set_ylabel("distance above the exact tour / the bound, %")
    ax[1, 1].set_title("The broker's tour: heuristics against a proof\n"
                       "solid = against Held–Karp (k ≤ 12), dotted = against the 1-tree bound")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].axvline(12.5, color="0.6", ls=":", lw=1)

    fig.suptitle("Stage 12 — greedy, dynamic programming, and the price of exactness", fontsize=13)
    fig.tight_layout()
    save_plot(fig, "stage12_optimisation.png")


def stage12(ctx, sched=None, knap=None, alloc=None, route=None):
    """Stage 12: what a greedy rule guarantees, what it does not, and what exactness costs.

    The four results are passed in when they have already been computed in their own cells; calling
    `stage12(ctx)` on a fresh context recomputes them at the size cap() allows."""
    sched = stage12_schedule(ctx) if sched is None else sched
    knap = stage12_knapsack(ctx) if knap is None else knap
    alloc = stage12_allocate(ctx) if alloc is None else alloc
    route = stage12_route(ctx) if route is None else route
    stage12_plot(sched, knap, alloc, route)
    ctx["optimisation"] = {
        "sched_n": sched["n"],
        "sched_count": int(sched["sched"]["appointments"].max()),
        "fcfs_ratio": float(sched["sched"].loc["first come, first served", "appointments"]
                            / sched["sched"]["appointments"].max()),
        "dp_value": float(sched["dp"]["value"]), "t_dp": sched["t_dp"], "t_greedy": sched["t_greedy"],
        "knap_value": float(knap["dp"]["value"]), "knap_greedy": float(knap["greedy"]["value"]),
        "knap_loss": float(knap["gap"]),
        "lp": float(alloc["lp"]["value"]), "integer": float(alloc["int"]["value"]),
        "greedy_plan": float(alloc["greedy"]["value"]), "shadow": float(alloc["shadow"]),
        "int_gap": float(alloc["lp"]["value"] / alloc["int"]["value"] - 1),
        "nn_gap": float(route["exact"]["NN gap"].iloc[-1]), "two_opt_gap": float(route["exact"]["2-opt gap"].iloc[-1]),
        "big_two_opt_gap": float(route["large"]["2-opt over 1-tree"].iloc[-1]),
        "big_spread": float(route["large"]["spread between starts"].iloc[-1]),
    }
    return ctx


ctx = stage12(ctx, sched=sched, knap=knap, alloc=alloc, route=route)

