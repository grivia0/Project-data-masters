# ==========================================================================
#  Stage 12.2 - linear programming, its dual, and the integer it rounds to
# ==========================================================================
def lp_budget(campaigns, budget, per_district=2):
    """The LP relaxation of the media plan, solved by HiGHS through `scipy.optimize.linprog`.

    `campaigns` is a list of (district, cost, predicted_views). Constraints: the total budget, and at most
    `per_district` campaigns per district (a fairness rule a media plan always has). Variables are fractional,
    so the answer is an upper bound on what any integer plan can reach - which is exactly what makes it useful
    as a yardstick."""
    n = len(campaigns)
    cost = np.array([c for _d, c, _v in campaigns], dtype=float)
    views = np.array([v for _d, _c, v in campaigns], dtype=float)
    rows, rhs = [np.zeros(n)], [float(budget)]
    rows[0][:] = cost
    for d in {c[0] for c in campaigns}:
        row = np.zeros(n)
        row[[i for i, c in enumerate(campaigns) if c[0] == d]] = 1.0
        rows.append(row)
        rhs.append(float(per_district))
    res = linprog(-views, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=(0, 1), method="highs")
    return {"x": res.x, "value": float(-res.fun), "status": int(res.status),
            "fractional": float(np.sum((res.x > 1e-9) & (res.x < 1 - 1e-9)))}


def dp_budget(campaigns, budget_units, per_district=2):
    """Exact integer optimum: DP over districts × budget units × the ≤7 subsets of each district's campaigns.

    Θ(D·B·2^c), which is only affordable because the budget is measured in small integer units. That is the
    same pseudo-polynomial trade as the knapsack, applied to a problem with one extra structural rule."""
    by_district = defaultdict(list)
    for i, (d, c, v) in enumerate(campaigns):
        by_district[d].append((int(round(c)), v, i))
    best = np.full(budget_units + 1, -np.inf)
    best[0] = 0.0
    picks = [dict() for _ in range(budget_units + 1)]        # budget -> {district: chosen campaign ids}
    for d, items in by_district.items():
        combos = [(0, 0.0, ())]
        for r in range(1, per_district + 1):
            for combo in itertools.combinations(items, r):
                combos.append((sum(c for c, _v, _i in combo), sum(v for _c, v, _i in combo),
                               tuple(i for _c, _v, i in combo)))
        new_best, new_picks = best.copy(), [dict(p) for p in picks]
        for spent in range(budget_units + 1):
            if not np.isfinite(best[spent]):
                continue
            for c, v, chosen in combos:
                total = spent + c
                if total <= budget_units and best[spent] + v > new_best[total] + 1e-12:
                    new_best[total] = best[spent] + v
                    state = dict(picks[spent])               # state before this district, then add the picks
                    if chosen:
                        state[d] = chosen
                    new_picks[total] = state
        best, picks = new_best, new_picks
    top = int(np.argmax(best))
    picked = sorted(i for ids in picks[top].values() for i in ids)
    return {"value": float(best[top]), "spent": top, "chosen": picked,
            "cost": float(sum(campaigns[i][1] for i in picked))}


def greedy_budget(campaigns, budget, per_district=2):
    """Θ(n log n) heuristic: buy campaigns by views per ruble until the budget or the district cap stops you."""
    order = sorted(range(len(campaigns)), key=lambda i: -(campaigns[i][2] / campaigns[i][1]))
    used, taken = defaultdict(int), []
    spent, views = 0.0, 0.0
    for i in order:
        d, c, v = campaigns[i]
        if used[d] < per_district and spent + c <= budget + 1e-9:
            used[d] += 1
            taken.append(i)
            spent += c
            views += v
    return {"value": views, "spent": spent, "chosen": sorted(taken)}


def shadow_price(campaigns, budget, per_district=2, step=1.0):
    """The dual, measured instead of read off: re-solve with one more ruble of budget and difference the value.

    A solver reports the same number in `res.ineqlin.marginals`; computing it by perturbation keeps the
    experiment independent of which scipy version is installed, and shows what a shadow price *is*."""
    base = lp_budget(campaigns, budget, per_district)["value"]
    more = lp_budget(campaigns, budget + step, per_district)["value"]
    return (more - base) / step
