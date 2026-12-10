# ==========================================================================
#  Stage 7.1 - the city as a weighted graph: districts, metro stations, roads, lines
# ==========================================================================
# The graph is a dictionary of adjacency dictionaries:  adj[u][v] = minutes.
# Weights are travel *minutes*, so "the fastest route" is a shortest path, while "the fewest
# district borders" is a different question (BFS), and A* may use straight-line distance as a
# lower bound only because no vehicle in the city is faster than MAX_KMH.
ROAD_KMH, METRO_KMH, WALK_KMH = 25.0, 40.0, 5.0
METRO_DWELL = 0.5                      # half a minute per stop
MAX_KMH = METRO_KMH                    # the fastest speed the heuristic is allowed to assume


def hav_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (haversine) - the length of an edge before the speed factor."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def minutes(km, kmh, dwell=0.0):
    """A distance becomes a weight: kilometres at a speed, plus a fixed stop penalty."""
    return km / kmh * 60.0 + dwell


def graph_new(nodes=()):
    """An empty adjacency dictionary for the given nodes."""
    return {u: {} for u in nodes}


def graph_add(adj, u, v, w, both=True):
    """Add one edge; both directions by default, because streets and metro lines run both ways."""
    au = adj.setdefault(u, {})
    au[v] = min(w, au.get(v, w))
    if both:
        av = adj.setdefault(v, {})
        av[u] = min(w, av.get(u, w))


def graph_edges(adj):
    """The undirected edge list, each edge once, with its weight."""
    seen, out = set(), []
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            key = (u, v) if u <= v else (v, u)
            if key not in seen:
                seen.add(key)
                out.append((key[0], key[1], w))
    return out


def graph_size(adj):
    """(V, E) of an adjacency dictionary - E counts undirected edges."""
    return len(adj), len(graph_edges(adj))



def build_city_graph(seed=SEED, k_roads=3, stations_per_district=3, n_lines=4):
    """Districts + metro stations in one graph. Returns (adj, xy, stations, districts)."""
    rng = np.random.default_rng(seed + 70)
    adj = graph_new()
    xy, districts, stations = {}, [], []

    for d, name in enumerate(DISTRICT_NAMES):
        node = f"D:{name}"
        adj[node] = {}
        xy[node] = (float(DISTRICT_CENTER[d, 0]), float(DISTRICT_CENTER[d, 1]))
        districts.append({"node": node, "name": name, "lat": float(DISTRICT_CENTER[d, 0]),
                          "lon": float(DISTRICT_CENTER[d, 1]),
                          "base_price": float(DISTRICT_BASE_PRICE[d])})

    # ---- metro stations: three per district, jittered around the district centre ----
    for d, name in enumerate(DISTRICT_NAMES):
        for j in range(stations_per_district):
            node = f"M:{d + 1:02d}-{j + 1}"          # numbered by district: the names really are unique
            lat = float(np.clip(DISTRICT_CENTER[d, 0] + rng.normal(0, 0.008),
                                CITY["lat_min"], CITY["lat_max"]))
            lon = float(np.clip(DISTRICT_CENTER[d, 1] + rng.normal(0, 0.008),
                                CITY["lon_min"], CITY["lon_max"]))
            adj[node] = {}
            xy[node] = (lat, lon)
            stations.append({"node": node, "district": f"D:{name}", "lat": lat, "lon": lon})

    # ---- roads: every district joins its k nearest district centres ----
    for name in DISTRICT_NAMES:
        u = f"D:{name}"
        near = sorted((hav_km(xy[u][0], xy[u][1], xy[f"D:{o}"][0], xy[f"D:{o}"][1]), f"D:{o}")
                      for o in DISTRICT_NAMES if o != name)[:k_roads]
        for km, v in near:
            graph_add(adj, u, v, minutes(km, ROAD_KMH))

    # ---- walking: each station to its own district centre ----
    for s in stations:
        km = hav_km(s["lat"], s["lon"], xy[s["district"]][0], xy[s["district"]][1])
        graph_add(adj, s["node"], s["district"], minutes(km, WALK_KMH))

    # ---- metro lines: four balanced north-south corridors over longitude, chained by latitude ----
    by_lon = sorted(range(len(stations)), key=lambda i: stations[i]["lon"])
    for k in range(n_lines):
        chunk = by_lon[k * len(stations) // n_lines:(k + 1) * len(stations) // n_lines]
        for i in chunk:
            stations[i]["line"] = k
        band = sorted((stations[i] for i in chunk), key=lambda s: s["lat"])
        for a, b in zip(band, band[1:]):
            km = hav_km(a["lat"], a["lon"], b["lat"], b["lon"])
            graph_add(adj, a["node"], b["node"], minutes(km, METRO_KMH, METRO_DWELL))
    return adj, xy, stations, districts


def price_dag(adj, districts):
    """Orient each district-district road edge from the more expensive district to the cheaper one.

    The base price per m² is a strictly decreasing potential along every edge, so no cycle can exist:
    a cycle would need a district to be cheaper than itself."""
    price = {d["node"]: d["base_price"] for d in districts}
    dag = {d["node"]: {} for d in districts}
    for u, v, w in graph_edges(adj):
        if u in price and v in price and price[u] != price[v]:
            hi, low = (u, v) if price[u] > price[v] else (v, u)
            dag[hi][low] = w
    return dag


G, G_XY, G_STATIONS, G_DISTRICTS = build_city_graph()
G_V, G_E = graph_size(G)
_deg = np.array([len(n) for n in G.values()])
print(f"city graph: {G_V} nodes ({len(G_DISTRICTS)} districts + {len(G_STATIONS)} stations), "
      f"{G_E} undirected edges ({2 * G_E} arcs), {G_E / (G_V * (G_V - 1) / 2):.1%} of all possible pairs")
print(f"           degree min {_deg.min()}, mean {_deg.mean():.1f}, max {_deg.max()}; an adjacency "
      f"matrix would need {G_V * G_V:,} cells for {2 * G_E} arcs, the dictionary stores {2 * G_E}")
print("           metro lines: " + ", ".join(f"line {k} has "
                                             f"{sum(1 for s in G_STATIONS if s['line'] == k)} stations"
                                             for k in range(4)))
