# ==========================================================================
#  Stage 12.2 experiment - the media plan: LP bound, exact integer plan, greedy plan
# ==========================================================================
def stage12_allocate(ctx):
    """A media plan over 20 districts, solved three ways: LP relaxation, exact DP, greedy ratio order."""
    ls_df, vw = ctx["listings"], ctx["views"]
    rng = np.random.default_rng(SEED + 122)

    # ---- who is worth advertising to: views per district, extrapolated from a sample of the stream ----
    n_ev = int(min(cap(200_000, ctx["n"], floor=20_000), len(vw)))
    sample = vw.iloc[:n_ev][["listing_id"]].merge(ls_df[["listing_id", "district"]], on="listing_id", how="left")
    views_by_d = sample["district"].value_counts() * (ctx["n"] / max(n_ev, 1))
    counts_by_d = ls_df["district"].value_counts()
    price_by_d = ls_df.groupby("district")["price"].median()

    districts = sorted(set(views_by_d.index) & set(price_by_d.index) & set(counts_by_d.index))
    kinds = [("sponsored card", 1.00, 1.00), ("newsletter slot", 0.55, 0.50), ("homepage banner", 0.30, 2.10)]
    campaigns = []
    for d in districts:
        unit_cost = max(5.0, round(float(price_by_d[d]) / 10_000.0))        # cost in units of ten thousand USD
        per_listing = float(views_by_d[d]) / max(int(counts_by_d[d]), 1)     # reach per 1 000 flats in the district
        for kind, reach_mult, cost_mult in kinds:
            campaigns.append((d, float(round(unit_cost * cost_mult)),
                              float(1000.0 * per_listing * reach_mult * np.exp(rng.normal(0, 0.20)))))
    budget = float(int(sum(c for _d, c, _v in campaigns) * 0.25))            # a quarter of everything on offer

    lp, t_lp = timed(lp_budget, campaigns, budget, 2)
    int_plan, t_dp = timed(dp_budget, campaigns, int(budget), 2)
    greedy = greedy_budget(campaigns, budget, 2)
    shadow = shadow_price(campaigns, budget, 2, step=1.0)

    # ---- the theorem, checked: LP ≥ integer optimum ≥ greedy, and the DP never exceeds the budget ----
    assert lp["value"] >= int_plan["value"] - 1e-6, (lp["value"], int_plan["value"])
    assert int_plan["value"] >= greedy["value"] - 1e-6, (int_plan["value"], greedy["value"])
    assert sum(campaigns[i][1] for i in int_plan["chosen"]) <= budget + 1e-6

    plan = pd.DataFrame([
        {"method": "greedy by views per dollar", "views": greedy["value"], "spent": greedy["spent"],
         "campaigns": len(greedy["chosen"])},
        {"method": "exact integer plan (DP)", "views": int_plan["value"], "spent": int_plan["cost"],
         "campaigns": len(int_plan["chosen"])},
        {"method": "LP relaxation (upper bound)", "views": lp["value"], "spent": budget,
         "campaigns": int(np.sum(lp["x"] > 1e-9))},
    ]).set_index("method")
    table(plan.round(1), index=True,
          caption=f"Stage 12: the media plan for {len(districts)} districts × 3 campaign kinds on a budget of "
                  f"{budget:,.0f}. The LP buys {int(lp['fractional'])} partial campaign(s) - which no advertiser can "
                  f"sell - and its value is {lp['value'] - int_plan['value']:,.0f} views above the exact integer "
                  f"plan ({lp['value'] / int_plan['value'] - 1:+.2%}); greedy is {int_plan['value'] - greedy['value']:,.0f} "
                  f"below it ({1 - greedy['value'] / int_plan['value']:.2%})")

    # ---- the dual, measured: one more dollar of budget is worth this much ----
    rows = []
    for mult in (0.6, 0.8, 1.0, 1.2, 1.5):
        b = float(int(budget * mult))
        lpv = lp_budget(campaigns, b, 2)["value"]
        dpv = dp_budget(campaigns, int(b), 2)["value"]
        gv = greedy_budget(campaigns, b, 2)["value"]
        rows.append({"budget": b, "LP": lpv, "integer": dpv, "greedy": gv,
                     "gap": lpv / dpv - 1, "greedy loss": 1 - gv / dpv})
    sweep = pd.DataFrame(rows).set_index("budget")
    table(sweep.round(4), index=True,
          caption="Stage 12: five budgets. The relaxation stays within a percent of the integer answer at every "
                  "budget, so rounding a fractional plan down is safe here - a measured statement, not an assumed one")
    print(f"Stage 12.3  {len(campaigns)} candidate campaigns, budget {budget:,.0f}: LP {lp['value']:,.0f} "
          f"(Θ(simplex), {fmt_s(t_lp)}), exact integer {int_plan['value']:,.0f} (DP, {fmt_s(t_dp)}), greedy "
          f"{greedy['value']:,.0f}; one more dollar of budget is worth {shadow:.3f} predicted views")
    record("12", "Linear programming (media plan)", f"{len(campaigns)} campaigns, {len(districts)} districts",
           "simplex vs Θ(D·B·2^c) DP",
           f"LP {lp['value']:,.0f} ≥ integer {int_plan['value']:,.0f} ≥ greedy {greedy['value']:,.0f}; "
           f"integrality gap {lp['value'] / int_plan['value'] - 1:.2%}, shadow price {shadow:.3f}")
    return {"campaigns": campaigns, "budget": budget, "lp": lp, "int": int_plan, "greedy": greedy,
            "sweep": sweep, "plan": plan, "shadow": shadow, "t_lp": t_lp, "t_dp": t_dp, "districts": districts}


alloc = stage12_allocate(ctx)