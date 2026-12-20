# %% [markdown]
# # Notebook 04 — Clustering: operating-context profiles (K-Means++, Hierarchical, DBSCAN extension)
# **Input features (labels excluded):** hour (sin/cos), month (sin/cos), temp, humidity, windspeed, workingday, weather — all *known before the hour*.
# `count`, `casual`, `registered` and the `high_demand` class are **never** used as inputs; they are only used *after* clustering to profile the clusters.
# The number of clusters is selected by elbow/silhouette/Davies–Bouldin/Calinski–Harabasz analysis and is not tied to the number of classes.

# %%
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import pdist
import joblib
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); X, y = split_xy(dev)
Z, front = transform_for_clustering(X); print("clustering matrix:", Z.shape, CLUSTER_FEATURES)
rng = np.random.RandomState(SEED)

# %% [markdown]
# ## 1. Choosing k — elbow + silhouette + Davies–Bouldin + Calinski–Harabasz
# %%
rows = []
for k in range(2, 11):
    km = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(Z)
    sil = silhouette_score(Z, km.labels_, sample_size=4000, random_state=SEED)
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil, "davies_bouldin": davies_bouldin_score(Z, km.labels_), "calinski_harabasz": calinski_harabasz_score(Z, km.labels_)})
sel = pd.DataFrame(rows).set_index("k"); display(sel.round(3)); sel.to_csv(RESULTS_DIR / "cluster_k_selection.csv")
fig, ax = plt.subplots(1, 4, figsize=(19, 3.8))
for a, (c, t) in zip(ax, [("inertia", "Elbow (inertia)"), ("silhouette", "Silhouette (↑)"), ("davies_bouldin", "Davies–Bouldin (↓)"), ("calinski_harabasz", "Calinski–Harabasz (↑)")]):
    a.plot(sel.index, sel[c], marker="o"); a.set_title(t); a.set_xlabel("k")
savefig("cluster_k_selection")
# k=2 is a trivial day/night split; profiling needs a richer segmentation -> choose best silhouette among k>=3 and check the elbow curve
K = int(sel.loc[3:, "silhouette"].idxmax()); print("selected k =", K, "| k=2 silhouette:", round(sel.loc[2, "silhouette"], 3), "| k=%d silhouette:" % K, round(sel.loc[K, "silhouette"], 3))

# %% [markdown]
# ## 2. E08 — random initialisation vs K-Means++ (30 repeated single-start runs, identical data and k)
# %%
runs = []
for seed in range(30):
    for init in ["random", "k-means++"]:
        t0 = time.perf_counter(); km = KMeans(K, init=init, n_init=1, random_state=seed).fit(Z); dt_ = time.perf_counter() - t0
        runs.append({"init": init, "seed": seed, "inertia": km.inertia_, "n_iter": km.n_iter_, "time_s": dt_, "silhouette": silhouette_score(Z, km.labels_, sample_size=3000, random_state=0)})
e08 = pd.DataFrame(runs); summ = e08.groupby("init").agg(["mean", "std", "min", "max"])[["inertia", "n_iter", "time_s", "silhouette"]]; display(summ.round(4)); summ.to_csv(RESULTS_DIR / "E08_init_summary.csv")
from scipy.stats import mannwhitneyu
u = mannwhitneyu(e08[e08.init == "random"].inertia, e08[e08.init == "k-means++"].inertia); print("Mann-Whitney U p-value (inertia):", u.pvalue)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, c in zip(ax, ["inertia", "n_iter", "silhouette"]): e08.boxplot(column=c, by="init", ax=a, grid=False); a.set_title(c); a.set_xlabel("")
plt.suptitle(f"E08: random vs k-means++ (30 runs, k={K})"); savefig("E08_init")

# %% [markdown]
# ## 3. Hierarchical (agglomerative) clustering — dendrogram & linkage comparison
# Agglomerative clustering needs the O(n²) distance matrix → a **random representative subset of 3,000 hours** (same subset used for the E09 comparison).
# %%
idx = rng.choice(len(Z), 3000, replace=False); Zs = Z[idx]
link_rows, coph = [], {}
for method in ["ward", "complete", "average", "single"]:
    L = linkage(Zs, method=method); c, _ = cophenet(L, pdist(Zs)); coph[method] = c
    lab = AgglomerativeClustering(K, linkage=method).fit_predict(Zs)
    link_rows.append({"linkage": method, "cophenetic_corr": c, "min_cluster_size": int(np.bincount(lab).min()), **cluster_metrics(Zs, lab)})
lk = pd.DataFrame(link_rows).set_index("linkage"); display(lk.round(3)); lk.to_csv(RESULTS_DIR / "hier_linkage.csv")
L = linkage(Zs, method="ward")
plt.figure(figsize=(11, 4.5)); dendrogram(L, truncate_mode="lastp", p=30, leaf_rotation=90, color_threshold=L[-(K - 1), 2]); plt.axhline(L[-(K - 1), 2], c="k", ls="--"); plt.title(f"Ward dendrogram (3,000-hour sample, last 30 merges) — cut for k={K}"); plt.ylabel("merge distance"); savefig("cluster_dendrogram")

# %% [markdown]
# ## 4. E09 — K-Means++ vs hierarchical on the same sample and same features
# %%
cmp = {}
km_s = KMeans(K, init="k-means++", n_init=10, random_state=SEED).fit(Zs)
cmp["KMeans++"] = {**cluster_metrics(Zs, km_s.labels_), "min_cluster_size": int(np.bincount(km_s.labels_).min())}
labs = {"KMeans++": km_s.labels_}
for m in ["ward", "complete", "average", "single"]:
    labs[f"Agglomerative-{m}"] = AgglomerativeClustering(K, linkage=m).fit_predict(Zs); cmp[f"Agglomerative-{m}"] = {**cluster_metrics(Zs, labs[f"Agglomerative-{m}"]), "min_cluster_size": int(np.bincount(labs[f"Agglomerative-{m}"]).min())}
e09 = pd.DataFrame(cmp).T; e09["ARI_vs_KMeans++"] = [adjusted_rand_score(labs["KMeans++"], labs[k]) for k in e09.index]; display(e09.round(3)); e09.to_csv(RESULTS_DIR / "E09_kmeans_vs_hier.csv")

# %% [markdown]
# ## 5. Advanced extension — DBSCAN (density-based)
# DBSCAN finds dense regions without specifying k and labels sparse points as noise; `eps` is read from the k-distance plot.
# %%
nn = NearestNeighbors(n_neighbors=10).fit(Zs); kd = np.sort(nn.kneighbors(Zs)[0][:, -1])
plt.figure(figsize=(6, 3.6)); plt.plot(kd); plt.ylabel("distance to 10th neighbour"); plt.xlabel("points (sorted)"); plt.title("DBSCAN k-distance plot"); savefig("cluster_dbscan_kdist")
db_rows = []
for eps in [0.8, 1.0, 1.3, 1.6, 2.0]:
    lab = DBSCAN(eps=eps, min_samples=10).fit_predict(Zs); core = lab >= 0; ncl = len(set(lab[core]))
    db_rows.append({"eps": eps, "n_clusters": ncl, "noise_%": 100 * (~core).mean(), **(cluster_metrics(Zs[core], lab[core]) if ncl > 1 else {"Silhouette": np.nan, "Davies_Bouldin": np.nan, "Calinski_Harabasz": np.nan})})
dbt = pd.DataFrame(db_rows); display(dbt.round(3)); dbt.to_csv(RESULTS_DIR / "cluster_dbscan.csv", index=False)

# %% [markdown]
# **Reading the metrics.** Silhouette ≈ 0.15 means the operating contexts form *overlapping, continuous* regimes (time of day and weather vary smoothly) rather than crisp islands:
# the clusters are useful *segments for profiling*, not natural species. Single/average linkage reach a high silhouette or Davies–Bouldin only by creating tiny outlier clusters (min size 1-6) — misleading for profiling.
#
# ## 6. Final model: K-Means++ on the whole development set, visualisation and cluster profiles
# %%
final_km = build_cluster_pipeline(KMeans(K, init="k-means++", n_init=20, random_state=SEED)).fit(X)
lab = final_km.predict(X); ev = cluster_metrics(Z, lab); print("final metrics:", {k: round(v, 3) for k, v in ev.items()})
joblib.dump(final_km, MODEL_DIR / "cluster_KMeans.joblib")
prof_df = X.copy(); prof_df["cluster"] = lab; prof_df["hour"] = dev.datetime.dt.hour; prof_df["month"] = dev.datetime.dt.month
prof_df["count"] = y.values; prof_df["casual"] = dev.casual.values; prof_df["registered"] = dev.registered.values
prof = prof_df.groupby("cluster").agg(size=("count", "size"), mean_count=("count", "mean"), median_count=("count", "median"), hour_mean=("hour", "mean"), temp=("temp", "mean"), humidity=("humidity", "mean"),
                                       windspeed=("windspeed", "mean"), workingday_share=("workingday", "mean"), bad_weather_share=("weather", lambda s: (s >= 3).mean()), registered_share=("registered", "sum"))
prof["registered_share"] = prof.registered_share / prof_df.groupby("cluster")["count"].sum(); prof["share_%"] = 100 * prof["size"] / len(prof_df)
hrs = prof_df.groupby("cluster")["hour"].agg(lambda s: ", ".join(str(h) for h in s.value_counts().index[:4])); prof["top_hours"] = hrs
mm = prof_df.groupby("cluster")["month"].agg(lambda s: ", ".join(str(h) for h in s.value_counts().index[:3])); prof["top_months"] = mm
display(prof.round(2)); prof.round(3).to_csv(RESULTS_DIR / "cluster_profiles.csv")

periods = {"night (0-5h)": range(0, 6), "morning (6-11h)": range(6, 12), "afternoon (12-17h)": range(12, 18), "evening (18-23h)": range(18, 24)}
gmean = prof_df[["temp", "humidity", "windspeed"]].mean()
def name_cluster(c):
    sub = prof_df[prof_df.cluster == c]
    share = {k: sub.hour.isin(list(v)).mean() for k, v in periods.items()}; period = max(share, key=share.get)
    t = "hot" if sub.temp.mean() > gmean.temp + 4 else ("cold/cool" if sub.temp.mean() < gmean.temp - 4 else "mild")
    extra = []
    if sub.humidity.mean() > gmean.humidity + 8: extra.append("humid")
    if sub.humidity.mean() < gmean.humidity - 8: extra.append("dry")
    if sub.windspeed.mean() > gmean.windspeed + 3: extra.append("windy")
    return f"{period.split(' ')[0]}-leaning, {t}" + (", " + "/".join(extra) if extra else "")
names = {c: f"C{c}: " + name_cluster(c) for c in prof.index}; save_json({str(k): v for k, v in names.items()}, "cluster_names.json"); print(names)
pc = PCA(2, random_state=SEED).fit_transform(Z); smp = rng.choice(len(Z), 4000, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sc = ax[0].scatter(pc[smp, 0], pc[smp, 1], c=lab[smp], cmap="tab10", s=6, alpha=.6); ax[0].set_title(f"K-Means++ clusters in PCA space (k={K})"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(*sc.legend_elements(), title="cluster")
hm = prof[["hour_mean", "temp", "humidity", "windspeed", "workingday_share", "bad_weather_share", "mean_count"]]; hz = (hm - hm.mean()) / hm.std()
im = ax[1].imshow(hz.values, cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2); ax[1].set_xticks(range(hz.shape[1])); ax[1].set_xticklabels(hz.columns, rotation=40, ha="right"); ax[1].set_yticks(range(len(hz))); ax[1].set_yticklabels([f"C{c}" for c in hz.index]); ax[1].set_title("Cluster profiles (z-scores of cluster means)"); ax[1].grid(False); plt.colorbar(im, ax=ax[1])
savefig("cluster_visual_profiles")
fig, ax = plt.subplots(figsize=(8, 3.8)); prof_df.boxplot(column="count", by="cluster", ax=ax, grid=False); plt.suptitle(""); ax.set_title("Demand (not used for clustering) by cluster — post-hoc validation"); ax.set_ylabel("rentals/hour"); savefig("cluster_demand_boxplot")
save_json({"k": K, **{k: float(v) for k, v in ev.items()}}, "cluster_final.json")
