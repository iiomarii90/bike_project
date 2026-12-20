# %% [markdown]
# # Notebook 05b — E04 (original vs engineered vs selected features) and E05 (PCA)
# Same folds / models / seeds as 05a. Only the factor under study changes.
# %%
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_regression, mutual_info_classif
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); X, y = split_xy(dev); groups = make_groups(dev)
THR = demand_threshold(y); yc = pd.Series(to_class_target(y, THR))
sp_r = get_splits("regression", X, y, groups); sp_c = get_splits("classification", X, yc, groups)
def with_select(pipe, k, score):
    pipe.steps.insert(-1, ("select", SelectKBest(score, k=k))); return pipe
def table(variants, mr, mc):
    rows = []
    for vn, v in variants.items():
        for mn, mk in mr.items():
            r = cv_evaluate(mk(v), X, y, sp_r, "regression"); rows.append({"variant": vn, "task": "regression", "model": mn, "metric": "RMSE", "mean": r["RMSE"], "std": r["RMSE_std"], "R2": r["R2"], "MAE": r["MAE"], "fit_s": r["fit_time"]})
        for mn, mk in mc.items():
            r = cv_evaluate(mk(v), X, yc, sp_c, "classification"); rows.append({"variant": vn, "task": "classification", "model": mn, "metric": "F1", "mean": r["F1"], "std": r["F1_std"], "R2": np.nan, "MAE": np.nan, "fit_s": r["fit_time"], "ROC_AUC": r["ROC_AUC"]})
    return pd.DataFrame(rows)
def barplot(df, name, title):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, (task, met) in zip(ax, [("regression", "RMSE"), ("classification", "F1")]):
        p = df[df.task == task].pivot(index="variant", columns="model", values="mean"); e = df[df.task == task].pivot(index="variant", columns="model", values="std")
        p.plot.bar(ax=a, yerr=e, capsize=3, rot=15); a.set_title(f"{title} — {task} ({met}, 5-fold CV)"); a.set_ylabel(met)
    savefig(name)

# %% [markdown]
# ## E04 — Original vs engineered vs selected features
# * **original**: the 8 raw columns (datetime cannot be used as-is) · **+ basic datetime**: hour, month, day-of-week, year (one-hot) ·
#   **engineered**: + cyclic encodings, rush-hour, weekend, interaction and missing-flag features · **engineered + SelectKBest(mutual information, k=30)**.
# %%
mr = {"Linear": lambda v: v["mk"](LinearRegression(), "standard", "regression"), "Tree(d=10)": lambda v: v["mk"](DecisionTreeRegressor(max_depth=10, random_state=SEED), "none", "regression"),
      "RandomForest(100)": lambda v: v["mk"](RandomForestRegressor(100, max_depth=18, max_features=.5, n_jobs=1, random_state=SEED), "none", "regression")}
mc = {"Logistic": lambda v: v["mk"](LogisticRegression(max_iter=3000), "standard", "classification"), "Tree(d=10)": lambda v: v["mk"](DecisionTreeClassifier(max_depth=10, random_state=SEED), "none", "classification"),
      "RandomForest(100)": lambda v: v["mk"](RandomForestClassifier(100, max_depth=18, max_features=.5, n_jobs=1, random_state=SEED), "none", "classification")}
def mkv(fs, k=None):
    def mk(est, sc, task):
        p = build_pipeline(est, feature_set=fs, scaler=sc)
        return with_select(p, k, mutual_info_regression if task == "regression" else mutual_info_classif) if k else p
    return {"mk": mk}
V4 = {"original (8 raw)": mkv("original"), "+ basic datetime": mkv("basic_dt"), "engineered (all)": mkv("engineered"), "engineered + SelectKBest(30)": mkv("engineered", 30)}
e04 = table(V4, mr, mc); display(e04.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3)); e04.to_csv(RESULTS_DIR / "E04_features.csv", index=False); barplot(e04, "E04_features", "E04 features")
nfeat = {vn: int(v["mk"](DecisionTreeRegressor(max_depth=3), "none", "regression").fit(X, y)[:-1].transform(X).shape[1]) for vn, v in V4.items()}; print("# input columns to the model:", nfeat); save_json(nfeat, "E04_nfeatures.json")

# %% [markdown]
# ## E05 — PCA: with vs without dimensionality reduction
# PCA is fitted inside the pipeline on the (standardised) training fold only; components keep 90 % / 95 % / 99 % of the variance.
# %%
def mkp(pc):
    def mk(est, sc, task): return build_pipeline(est, scaler="standard", pca=pc)
    return {"mk": mk}
V5 = {"no PCA": mkv("engineered"), "PCA 99 %": mkp(0.99), "PCA 95 %": mkp(0.95), "PCA 90 %": mkp(0.90)}
mr5 = {k: mr[k] for k in ["Linear", "Tree(d=10)", "RandomForest(100)"]}; mc5 = {k: mc[k] for k in ["Logistic", "Tree(d=10)", "RandomForest(100)"]}
def nostd(v): return v
e05 = table(V5, mr5, mc5); display(e05.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3)); e05.to_csv(RESULTS_DIR / "E05_pca.csv", index=False); barplot(e05, "E05_pca", "E05 PCA")
ncomp = {}
for vn, v in V5.items():
    p = v["mk"](DecisionTreeRegressor(max_depth=3), "standard", "regression").fit(X, y); ncomp[vn] = int(p[:-1].transform(X).shape[1])
print("# dimensions after reduction:", ncomp); save_json(ncomp, "E05_ncomp.json")
