t0 = time.perf_counter()
users = generate_users()
views = generate_views()
t_users_views = time.perf_counter() - t0

print(f"users: {len(users):,} rows | budget {users['budget'].mean():,.0f} USD on average "
      f"({users['budget'].min():,.0f} - {users['budget'].max():,.0f})")
print(f"views: {len(views):,} rows | {views['listing_id'].nunique():,} different listings, "
      f"{views['user_id'].nunique():,} different buyers, {t_users_views:.2f} s")
print("the 1 % most popular listings collect "
      f"{views['listing_id'].value_counts().head(max(1, N_LISTINGS // 100)).sum() / len(views):.1%} of all views")
views.head(5)
