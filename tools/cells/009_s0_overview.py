# ---- data overview: 4 plots that show the distributions used in Stage 0 ----
fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))

ax[0, 0].hist(listings["price"], bins=60, color="#3b6ea5")
ax[0, 0].set(title="Listing price distribution", xlabel="price, USD", ylabel="listings")

rank = views["listing_id"].value_counts().to_numpy()
ax[0, 1].loglog(np.arange(1, len(rank) + 1), rank, color="#a53b6e")
ax[0, 1].set(title="Listing popularity (Zipf law)", xlabel="rank of the listing", ylabel="views")

hours = pd.to_datetime(views["time"]).dt.hour
h_counts = hours.value_counts().sort_index()
ax[1, 0].bar(h_counts.index, h_counts.to_numpy(), color="#4a9c6d")
ax[1, 0].set(title="View events by hour of day (time-of-day intensity)", xlabel="hour", ylabel="views")

by_district = listings.groupby("district")["price"].median().sort_values().tail(10)
ax[1, 1].barh(by_district.index, by_district.to_numpy(), color="#8a6d3b")
ax[1, 1].set(title="Median price by district (top 10)", xlabel="USD")
fig.tight_layout()
save_plot(fig, "stage0_data_overview.png")
