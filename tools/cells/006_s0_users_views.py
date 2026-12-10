# ==========================================================================
#  Stage 0.2 - users.csv and views.csv (the main table, N = 1 000 000 rows)
# ==========================================================================
def generate_users(n_users=N_USERS, seed=SEED):
    """Buyers: budget is derived from the price level of the district they prefer."""
    rng = np.random.default_rng(seed + 2)
    pref = rng.choice(len(DISTRICTS), size=n_users, p=DISTRICT_P)
    target_area = np.exp(rng.normal(4.0, 0.35, n_users))          # ~55 m^2 wanted
    budget = DISTRICT_BASE_PRICE[pref] * target_area * np.exp(rng.normal(0, 0.18, n_users))
    budget = np.maximum(np.round(budget / 1000.0) * 1000.0, 8000.0)
    return pd.DataFrame({"user_id": np.arange(1, n_users + 1),
                         "budget": budget,
                         "preferred_district": np.array(DISTRICT_NAMES, dtype=object)[pref]})


def zipf_sample(rng, n, size, exponent):
    """Inverse-CDF sampling from a Zipf law over `size` items (fast for 10^6 draws)."""
    w = 1.0 / np.arange(1, size + 1) ** exponent
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return np.searchsorted(cdf, rng.random(n), side="right")


def generate_views(n=N, n_users=N_USERS, n_listings=N_LISTINGS, seed=SEED, days=60):
    """View events: Zipf popularity of listings, uniform buyers, time-of-day intensity."""
    rng = np.random.default_rng(seed + 3)
    # listings sorted by popularity: rank 1 is the most viewed one
    popularity_order = rng.permutation(n_listings)
    listing_id = popularity_order[zipf_sample(rng, n, n_listings, exponent=1.1)] + 1
    user_id = zipf_sample(rng, n, n_users, exponent=0.5) + 1
    hour_p = np.array([2, 1, 1, 1, 1, 2, 3, 5, 8, 12, 15, 14, 12, 10, 10, 11, 13, 16, 19, 21,
                       16, 11, 7, 4], dtype=float)
    ts = (END_DATE
          - pd.to_timedelta(rng.integers(0, days, n), unit="D")
          - pd.to_timedelta(rng.choice(24, size=n, p=hour_p / hour_p.sum()), unit="h")
          - pd.to_timedelta(rng.integers(0, 60, n), unit="m")
          - pd.to_timedelta(rng.integers(0, 60, n), unit="s"))
    seconds = np.clip(np.round(np.exp(rng.normal(4.3, 1.0, n))), 3, 1800).astype(np.int64)
    return pd.DataFrame({"user_id": user_id,
                         "listing_id": listing_id,
                         "time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                         "seconds": seconds})
