# %% [markdown]
# # Notebook 05a — Controlled experiments E01 (missing values), E02 (outliers), E03 (scaling)
# Rules: development set only, **identical folds** for every variant (regression: GroupKFold by day; classification: StratifiedGroupKFold),
# one factor changed at a time, everything else fixed (engineered features, seed 42). The independent test set is **not** used here.
# Light-weight, fast models make the comparisons clean: Linear/Ridge, Logistic, Decision Tree (depth 10), KNN.

# %%
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.cluster import KMeans
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); X, y = split_xy(dev); groups = make_groups(dev)
THR = demand_threshold(y); yc = pd.Series(to_class_target(y, THR))
sp_r = get_splits("regression", X, y, groups); sp_c = get_splits("classification", X, yc, groups)
def run(variants, models_r, models_c, **kw):
    """variants: {name: dict(build kwargs / filters)}; returns tidy table of CV RMSE / F1 (mean ± std)."""
    rows = []
    for vn, v in variants.items():
        for mn, mk in models_r.items():
            if v.get("skip_if") and mn in v["skip_if"]: continue
            r = cv_evaluate(mk(v), X, y, sp_r, "regression", train_filter=v.get("filter_r")); rows.append({"variant": vn, "task": "regression", "model": mn, "metric": "RMSE", "mean": r["RMSE"], "std": r["RMSE_std"], "R2": r["R2"], "MAE": r["MAE"], "fit_s": r["fit_time"]})
        for mn, mk in models_c.items():
            if v.get("skip_if") and mn in v["skip_if"]: continue
            r = cv_evaluate(mk(v), X, yc, sp_c, "classification", train_filter=v.get("filter_c")); rows.append({"variant": vn, "task": "classification", "model": mn, "metric": "F1", "mean": r["F1"], "std": r["F1_std"], "R2": np.nan, "MAE": np.nan, "fit_s": r["fit_time"], "ROC_AUC": r["ROC_AUC"]})
    return pd.DataFrame(rows)
def barplot(df, name, title):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, (task, met) in zip(ax, [("regression", "RMSE"), ("classification", "F1")]):
        p = df[df.task == task].pivot(index="variant", columns="model", values="mean"); e = df[df.task == task].pivot(index="variant", columns="model", values="std")
        p.plot.bar(ax=a, yerr=e, capsize=3, rot=20); a.set_title(f"{title} — {task} ({met}, 5-fold CV)"); a.set_ylabel(met)
    savefig(name)

# %% [markdown]
# ## E01 — Missing values
# Hidden missingness: windspeed==0 (1,313 rows) and humidity==0 (22 rows). Strategies compared (everything else identical):
# **untreated** (zeros kept as real values) · **median** · **mean** · **KNN (k=5)** · **iterative/regression (BayesianRidge)** · **native NaN support** (tree splits learn where to send NaN; only for models that support it).
# %%
MR = {"Linear": lambda v: build_pipeline(LinearRegression(), imputer=v["imp"], zero_as_missing=v["zam"]), "Tree": lambda v: build_pipeline(DecisionTreeRegressor(max_depth=10, random_state=SEED), scaler="none", imputer=v["imp"], zero_as_missing=v["zam"])}
MC = {"Logistic": lambda v: build_pipeline(LogisticRegression(max_iter=3000), imputer=v["imp"], zero_as_missing=v["zam"]), "Tree": lambda v: build_pipeline(DecisionTreeClassifier(max_depth=10, random_state=SEED), scaler="none", imputer=v["imp"], zero_as_missing=v["zam"])}
V1 = {"untreated (zeros kept)": dict(imp="median", zam=False), "median": dict(imp="median", zam=True), "mean": dict(imp="mean", zam=True), "KNN k=5": dict(imp="knn", zam=True),
      "iterative (BayesianRidge)": dict(imp="iterative", zam=True), "native NaN (tree only)": dict(imp="none", zam=True, skip_if=["Linear", "Logistic"])}
e01 = run(V1, MR, MC); display(e01.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3)); e01.to_csv(RESULTS_DIR / "E01_missing_values.csv", index=False); barplot(e01, "E01_missing", "E01 missing-value strategies")

# %% [markdown]
# ## E02 — Outliers
# Count outliers are genuine rush-hour peaks (see notebook 01) → *retain valid extremes*. We compare **retaining everything** with
# (a) dropping only the **22 invalid** humidity==0 records, (b) removing feature outliers by **IQR** (humidity/windspeed/temp), (c) removing **Z>3** feature outliers,
# (d) removing **target outliers** by IQR (regression only — removes the very hours the operator cares about). Filters apply to the *training part of each fold only*; validation folds are untouched.
# %%
def f_invalid(Xtr, ytr): return (Xtr.humidity > 0).values
def f_iqr(Xtr, ytr):
    keep = np.ones(len(Xtr), bool)
    for c in ["temp", "humidity", "windspeed"]:
        s = Xtr[c].replace(0, np.nan); q1, q3 = s.quantile([.25, .75]); i = q3 - q1; keep &= ~((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).fillna(False).values
    return keep
def f_z(Xtr, ytr):
    keep = np.ones(len(Xtr), bool)
    for c in ["temp", "humidity", "windspeed"]:
        s = Xtr[c].replace(0, np.nan); keep &= ~(((s - s.mean()) / s.std()).abs() > 3).fillna(False).values
    return keep
def f_target(Xtr, ytr):
    q1, q3 = ytr.quantile([.25, .75]); i = q3 - q1; return ((ytr >= q1 - 1.5 * i) & (ytr <= q3 + 1.5 * i)).values
MR2 = {"Linear": lambda v: build_pipeline(LinearRegression()), "Tree": lambda v: build_pipeline(DecisionTreeRegressor(max_depth=10, random_state=SEED), scaler="none")}
MC2 = {"Logistic": lambda v: build_pipeline(LogisticRegression(max_iter=3000)), "Tree": lambda v: build_pipeline(DecisionTreeClassifier(max_depth=10, random_state=SEED), scaler="none")}
V2 = {"retain all (default)": {}, "drop invalid humidity==0 only": dict(filter_r=f_invalid, filter_c=f_invalid), "remove feature outliers (IQR)": dict(filter_r=f_iqr, filter_c=f_iqr),
      "remove feature outliers (|Z|>3)": dict(filter_r=f_z, filter_c=f_z), "remove target outliers (IQR)": dict(filter_r=f_target, skip_c=True)}
rows = []
for vn, v in V2.items():
    for mn, mk in MR2.items():
        r = cv_evaluate(mk(v), X, y, sp_r, "regression", train_filter=v.get("filter_r")); rows.append({"variant": vn, "task": "regression", "model": mn, "metric": "RMSE", "mean": r["RMSE"], "std": r["RMSE_std"], "R2": r["R2"], "MAE": r["MAE"]})
    if not v.get("skip_c"):
        for mn, mk in MC2.items():
            r = cv_evaluate(mk(v), X, yc, sp_c, "classification", train_filter=v.get("filter_c")); rows.append({"variant": vn, "task": "classification", "model": mn, "metric": "F1", "mean": r["F1"], "std": r["F1_std"], "R2": np.nan, "MAE": np.nan})
e02 = pd.DataFrame(rows); display(e02.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3)); e02.to_csv(RESULTS_DIR / "E02_outliers.csv", index=False); barplot(e02, "E02_outliers", "E02 outlier treatment")
n_removed = {"IQR features": int((~f_iqr(X, y)).sum()), "Z>3 features": int((~f_z(X, y)).sum()), "IQR target": int((~f_target(X, y)).sum()), "invalid humidity": int((~f_invalid(X, y)).sum())}; print("rows removed from the development set by each filter:", n_removed)
save_json(n_removed, "E02_removed.json")

# %% [markdown]
# ## E03 — Scaling: none vs standardisation vs min-max
# Scale-sensitive models (Ridge, Logistic Regression, KNN, K-Means) vs scale-invariant (Decision Tree). Scaling is fitted on the training fold only (inside the Pipeline).
# %%
V3 = {"no scaling": dict(sc="none"), "standardisation": dict(sc="standard"), "min-max": dict(sc="minmax")}
MR3 = {"Ridge(α=1)": lambda v: build_pipeline(Ridge(alpha=1.0), scaler=v["sc"]), "KNN(k=10)": lambda v: build_pipeline(KNeighborsRegressor(10), scaler=v["sc"]), "Tree": lambda v: build_pipeline(DecisionTreeRegressor(max_depth=10, random_state=SEED), scaler=v["sc"])}
MC3 = {"Logistic": lambda v: build_pipeline(LogisticRegression(max_iter=5000), scaler=v["sc"]), "KNN(k=10)": lambda v: build_pipeline(KNeighborsClassifier(10), scaler=v["sc"]), "Tree": lambda v: build_pipeline(DecisionTreeClassifier(max_depth=10, random_state=SEED), scaler=v["sc"])}
e03 = run(V3, MR3, MC3); display(e03.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3)); e03.to_csv(RESULTS_DIR / "E03_scaling.csv", index=False); barplot(e03, "E03_scaling", "E03 scaling")
km_rows = []
for sc in ["none", "standard", "minmax"]:
    Zk = transform_for_clustering(X, scaler=sc)[0]; lab = KMeans(3, init="k-means++", n_init=10, random_state=SEED).fit_predict(Zk)
    km_rows.append({"scaling": sc, "silhouette": silhouette_score(Zk, lab, sample_size=4000, random_state=SEED), "cluster_sizes": np.bincount(lab).tolist()})
display(pd.DataFrame(km_rows).round(3)); pd.DataFrame(km_rows).to_csv(RESULTS_DIR / "E03_kmeans_scaling.csv", index=False)
