# ==========================================================================
#  Stage 11.4 - process mining: sessions, directly-follows graph, alpha-miner
# ==========================================================================
def build_sessions(user, ts, act, gap=1800):
    """Θ(E log E) - the sort dominates. A new session starts when the buyer changes or goes quiet for `gap`s.

    Sorting 10⁶ events costs a fraction of a second in numpy and is what an event-log pipeline actually pays;
    every step after it is a linear pass."""
    order = np.lexsort((ts, user))                          # by buyer, then time
    u, t, a = user[order], ts[order], act[order]
    new = np.empty(u.size, dtype=bool)
    new[0] = True
    new[1:] = (u[1:] != u[:-1]) | (t[1:] - t[:-1] > gap)
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], u.size)
    sessions = [a[s:e].tolist() for s, e in zip(starts, ends)]
    return {"sessions": sessions, "lengths": np.diff(np.append(starts, u.size)),
            "n_sessions": int(starts.size)}


def directly_follows(sessions):
    """Counter of (a, b) over consecutive events inside a session, plus the start and end activity counts."""
    dfg, start, end, n_events = Counter(), Counter(), Counter(), 0
    for s in sessions:
        start[s[0]] += 1
        end[s[-1]] += 1
        n_events += len(s)
        for x, y in zip(s, s[1:]):
            dfg[(x, y)] += 1
    return {"dfg": dfg, "start": start, "end": end, "events": n_events}


def alpha_miner(dfg):
    """The alpha algorithm's causality filter: a → b when a is followed by b and b is never followed by a.

    Arcs that occur in both directions are not causality, they are noise or a loop - so they are dropped from
    the model and counted separately, which is the honest way to report them."""
    causal = {e for e in dfg if e[0] != e[1] and dfg.get((e[1], e[0]), 0) == 0}
    loops = {e for e in dfg if dfg.get((e[1], e[0]), 0) > 0}
    return {"causal": causal, "loops": loops}


def replay_fitness(dfg, model):
    """Share of observed transitions the model allows - a token-replay-free, arc-level fitness."""
    total = sum(dfg.values())
    fits = sum(c for (a, b), c in dfg.items() if (a, b) in model["causal"] or a == b)
    return fits / total if total else 0.0


def dwell_stats(act, seconds):
    """Median seconds per activity - the bottleneck is the one buyers spend the longest on."""
    out = {}
    for name in np.unique(act):
        out[str(name)] = float(np.median(seconds[act == name]))
    return out


def session_funnel(lengths, steps=(1, 2, 3, 5, 10)):
    """How many sessions survive each depth: the funnel Stage 13 will parallelise."""
    return {k: int((lengths >= k).sum()) for k in steps}
