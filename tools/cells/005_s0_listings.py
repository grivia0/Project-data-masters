# ==========================================================================
#  Stage 0.1 - listings.csv
# ==========================================================================
END_DATE = pd.Timestamp("2026-12-01 00:00:00")     # fixed "today" -> reproducible timestamps


def build_streets():
    """5 streets per district (90 street names in total, all different)."""
    per_district = {}
    for d in range(len(DISTRICTS)):
        names = [STREET_STEMS[(d * 3 + j) % len(STREET_STEMS)] + STREET_SUFFIX[(d + j) % len(STREET_SUFFIX)]
                 for j in range(5)]
        per_district[DISTRICTS[d][0]] = names
    return per_district


STREETS = build_streets()


def make_descriptions(rng, n):
    """Random description paragraphs: 9-18 words over the vocabulary of the portal."""
    counts = rng.integers(9, 19, n)
    picks = rng.integers(0, len(VOCAB), int(counts.sum()))
    texts, pos = [], 0
    for c in counts:
        texts.append(" ".join([VOCAB[i] for i in picks[pos:pos + c]]))
        pos += c
    return texts


def mutate_description(desc, rng):
    """Change one word (a synonym if possible) -> high but not perfect Jaccard similarity."""
    words = desc.split()
    i = int(rng.integers(0, len(words)))
    words[i] = SYNONYMS.get(words[i], VOCAB[int(rng.integers(0, len(VOCAB)))])
    return " ".join(words)


def unique_addresses(rng, districts, names_by_district):
    """Unique (street, house, apartment) triples per district -> unique listing addresses."""
    street = np.empty(districts.size, dtype=object)
    house = np.empty(districts.size, dtype=np.int64)
    apt = np.empty(districts.size, dtype=np.int64)
    for d in range(len(DISTRICTS)):
        idx = np.flatnonzero(districts == d)
        if idx.size == 0:
            continue
        names = np.array(names_by_district[DISTRICT_NAMES[d]], dtype=object)
        capacity = names.size * 400 * 60
        perm = rng.permutation(capacity)[:idx.size]
        street[idx] = names[perm // (400 * 60)]
        house[idx] = (perm % (400 * 60)) // 60 + 1
        apt[idx] = perm % 60 + 1
    return street, house, apt


def generate_listings(n_listings=N_LISTINGS, seed=SEED, dup_share=0.05):
    """Return the listings DataFrame (5 % planted duplicates are added for Stage 10)."""
    rng = np.random.default_rng(seed + 1)
    n_dup = int(round(dup_share * n_listings))
    n_base = n_listings - n_dup

    dist = rng.choice(len(DISTRICTS), size=n_base, p=DISTRICT_P)
    typ = rng.choice(len(TYPES), size=n_base, p=TYPE_P)
    street, house, apt = unique_addresses(rng, dist, STREETS)

    # ---- area (lognormal per type), rooms (from the area), price (district price per m^2) ----
    area = np.empty(n_base)
    for k, name in enumerate(TYPES):
        m = typ == k
        mu, sd = TYPE_AREA[name]
        area[m] = np.exp(rng.normal(mu, sd, int(m.sum())))
    area = np.round(np.clip(area, 9.0, 600.0), 1)

    rooms = np.ones(n_base, dtype=np.int64)
    free = ~np.isin(TYPES[typ], ["studio", "room"])
    rooms[free] = np.clip(np.round(area[free] / 26.0 + rng.normal(0, 0.45, int(free.sum()))), 1, 6)

    price_factor = np.array([TYPE_PRICE_FACTOR[t] for t in TYPES])[typ]
    price = DISTRICT_BASE_PRICE[dist] * area * price_factor * np.exp(rng.normal(0, 0.11, n_base))
    price = np.maximum(np.round(price / 100.0) * 100.0, 5000.0)

    # ---- coordinates: district centre + Gaussian jitter, clipped to the city box ----
    lat = np.clip(DISTRICT_CENTER[dist, 0] + rng.normal(0, 0.012, n_base), CITY["lat_min"], CITY["lat_max"])
    lon = np.clip(DISTRICT_CENTER[dist, 1] + rng.normal(0, 0.012, n_base), CITY["lon_min"], CITY["lon_max"])

    # ---- residential complex (only for apartments) ----
    complex_name = np.array([""] * n_base, dtype=object)
    m = (rng.random(n_base) < 0.70) & np.isin(TYPES[typ], ["flat", "studio", "townhouse"])
    complex_name[m] = rng.choice(COMPLEXES, size=int(m.sum()))

    # ---- listing date over the last 2 years, with time-of-day intensity ----
    hour_p = np.array([1, 1, 1, 1, 1, 2, 3, 5, 8, 12, 16, 15, 12, 10, 10, 11, 13, 16, 18, 17,
                       12, 8, 5, 3], dtype=float)
    listed = (END_DATE
              - pd.to_timedelta(rng.integers(0, 730, n_base), unit="D")
              - pd.to_timedelta(rng.choice(24, size=n_base, p=hour_p / hour_p.sum()), unit="h")
              - pd.to_timedelta(rng.integers(0, 60, n_base), unit="m"))
    desc = np.array(make_descriptions(rng, n_base), dtype=object)

    # ---- planted duplicates: 5 % of the listings copy another flat of the same district ----
    src = rng.integers(0, n_base, n_dup)
    d_street, d_house, d_apt = unique_addresses(rng, dist[src], STREETS)
    dup_desc = np.array([mutate_description(desc[s], rng) for s in src], dtype=object)

    cat = lambda base_arr, dup_arr: np.concatenate([base_arr, dup_arr])   # noqa: E731
    dist = cat(dist, dist[src])
    typ = cat(typ, typ[src])
    street = cat(street, d_street)
    house = cat(house, d_house)
    apt = cat(apt, d_apt)
    area = cat(area, area[src])
    rooms = cat(rooms, rooms[src])
    price = cat(price, np.round(price[src] * rng.uniform(0.97, 1.03, n_dup) / 100.0) * 100.0)
    complex_name = cat(complex_name, complex_name[src])
    lat = cat(lat, lat[src] + rng.normal(0, 0.0006, n_dup))
    lon = cat(lon, lon[src] + rng.normal(0, 0.0006, n_dup))
    listed = cat(listed, listed[src] + pd.to_timedelta(rng.integers(-3, 4, n_dup), unit="D"))
    desc = cat(desc, dup_desc)
    dup_src = np.concatenate([np.full(n_base, -1), src])

    # ---- shuffle so that duplicates are not adjacent, then number the rows ----
    perm = rng.permutation(n_listings)
    inv = np.empty(n_listings, dtype=np.int64)
    inv[perm] = np.arange(n_listings)
    listing_id = np.arange(1, n_listings + 1)
    dup_of = np.where(dup_src < 0, 0, listing_id[inv[np.maximum(dup_src, 0)]])

    df = pd.DataFrame({
        "listing_id": listing_id,
        "type": TYPES[typ[perm]],
        "district": np.array(DISTRICT_NAMES, dtype=object)[dist[perm]],
        "street": street[perm],
        "house_no": house[perm],
        "apt_no": apt[perm],
        "complex": complex_name[perm],
        "area": area[perm],
        "rooms": rooms[perm],
        "price": price[perm],
        "description": desc[perm],
        "lat": np.round(lat[perm], 6),
        "lon": np.round(lon[perm], 6),
        "listed_at": pd.Series(listed[perm]).dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        "dup_of": dup_of[perm],
    })
    df["address"] = (df["district"] + " district, "
                     + np.where(df["complex"] != "", df["complex"] + ", ", "")
                     + df["street"] + " " + df["house_no"].astype(str) + "-" + df["apt_no"].astype(str))
    return df[["listing_id", "type", "district", "street", "house_no", "apt_no", "complex", "address",
               "area", "rooms", "price", "description", "lat", "lon", "listed_at", "dup_of"]]


t0 = time.perf_counter()
listings = generate_listings()
t_listings = time.perf_counter() - t0
print(f"listings: {len(listings):,} rows generated in {fmt_s(t_listings)}")
print(f"          {listings['address'].nunique():,} unique addresses, "
      f"{int((listings['dup_of'] > 0).sum()):,} planted duplicates "
      f"({(listings['dup_of'] > 0).mean():.1%}), "
      f"price {listings['price'].min():,.0f} - {listings['price'].max():,.0f} USD")
listings.head(5)
