# %% [markdown]
# # Notebook 02 — Regression: predict hourly `count`
# Models: Linear Regression · Decision Tree Regressor · AdaBoost Regressor · (extension) Random Forest & XGBoost.
# Protocol: development set = first 80 % of the timeline, 5-fold **GroupKFold by day** (identical folds for every model),
# tuning with GridSearchCV/RandomizedSearchCV on the same folds, final evaluation **once** on the independent chronological test set.

# %%
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBRegressor
import joblib
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["datetime"])
X, y = split_xy(dev); Xt, yt = split_xy(test); groups = make_groups(dev)
splits = get_splits("regression", X, y, groups)
print(len(X), len(Xt), [len(v) for _, v in splits])
results, fitted = {}, {}

# %% [markdown]
# ## 1. Linear Regression — fitting objective and error analysis
# OLS minimises the residual sum of squares  **min_β Σ (yᵢ − xᵢᵀβ)²**  (closed form β = (XᵀX)⁻¹Xᵀy).
# It assumes a linear, homoscedastic, Gaussian-error relation. Demand is right-skewed and non-negative, so we also fit the same model on
# `log1p(count)` (back-transformed) and compare.
# %%
lr = build_pipeline(LinearRegression())
lr_log = build_pipeline(TransformedTargetRegressor(LinearRegression(), func=np.log1p, inverse_func=np.expm1))
results["LinearRegression"] = cv_evaluate(lr, X, y, splits, "regression")
results["LinearRegression (log1p target)"] = cv_evaluate(lr_log, X, y, splits, "regression")
display(summarize(results, REG_METRICS))

# %%
for nm, p in [("LinearRegression", lr), ("LinearRegression (log1p target)", lr_log)]:
    p.fit(X, y); fitted[nm] = p
p = fitted["LinearRegression"]; pred_dev = p.predict(X); res = y - pred_dev
# in-sample predicted-vs-actual and residuals are shown on out-of-fold predictions to avoid optimism
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(lr, X, y, cv=splits); oof_log = cross_val_predict(lr_log, X, y, cv=splits)
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for r, (nm, o) in enumerate([("Linear (raw target)", oof), ("Linear (log1p target)", oof_log)]):
    ax[r, 0].scatter(y, o, s=5, alpha=.35); ax[r, 0].plot([0, y.max()], [0, y.max()], "r--"); ax[r, 0].set_xlabel("actual"); ax[r, 0].set_ylabel("predicted (out-of-fold)"); ax[r, 0].set_title(f"{nm}: predicted vs actual")
    rr = y - o; ax[r, 1].scatter(o, rr, s=5, alpha=.35); ax[r, 1].axhline(0, c="r"); ax[r, 1].set_xlabel("predicted"); ax[r, 1].set_ylabel("residual"); ax[r, 1].set_title("residuals vs predicted")
    ax[r, 2].hist(rr, bins=60, color="#54A24B"); ax[r, 2].set_title(f"residual histogram (mean={rr.mean():.1f}, skew={rr.skew():.2f})")
savefig("reg_linear_diagnostics")
print("negative predictions (raw target):", int((oof < 0).sum()), "| (log target):", int((oof_log < 0).sum()))
eh = pd.DataFrame({"hour": dev.datetime.dt.hour, "abs_err": np.abs(y - oof)}).groupby("hour").abs_err.mean()
eh.plot.bar(figsize=(8, 3.4), color="#E45756"); plt.title("Linear Regression: MAE by hour of day (errors concentrate at the rush hours)"); plt.ylabel("MAE"); savefig("reg_linear_error_by_hour")
coef = pd.Series(lr.named_steps["model"].coef_, index=lr.named_steps["prep"].get_feature_names_out()).sort_values(); display(pd.concat([coef.head(5), coef.tail(5)]).round(1).to_frame("coefficient (standardised units)"))

# %% [markdown]
# ## 2. Decision Tree Regressor — depth, pruning and over-fitting
# %%
depths = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
rows = []
for d in depths:
    tr = cv_evaluate(build_pipeline(DecisionTreeRegressor(max_depth=d, random_state=SEED), scaler="none"), X, y, splits, "regression")
    p_ = build_pipeline(DecisionTreeRegressor(max_depth=d, random_state=SEED), scaler="none").fit(X, y)
    train_rmse = reg_metrics(y, p_.predict(X))["RMSE"]
    rows.append({"max_depth": "None" if d is None else d, "train_RMSE": train_rmse, "cv_RMSE": tr["RMSE"], "cv_RMSE_std": tr["RMSE_std"], "n_leaves": p_.named_steps["model"].get_n_leaves()})
depth_df = pd.DataFrame(rows); display(depth_df.round(2)); depth_df.to_csv(RESULTS_DIR / "reg_tree_depth.csv", index=False)
plt.figure(figsize=(7, 4)); xs = depth_df.max_depth.astype(str)
plt.plot(xs, depth_df.train_RMSE, marker="o", label="train RMSE"); plt.plot(xs, depth_df.cv_RMSE, marker="o", label="5-fold CV RMSE"); plt.legend(); plt.xlabel("max_depth"); plt.ylabel("RMSE"); plt.title("Decision-tree regressor: over-fitting with depth"); savefig("reg_tree_depth")

# cost-complexity pruning
base = build_pipeline(DecisionTreeRegressor(random_state=SEED), scaler="none").fit(X, y)
Zd = base[:-1].transform(X)
path = DecisionTreeRegressor(random_state=SEED).cost_complexity_pruning_path(Zd, y)
alphas = np.unique(np.round(path.ccp_alphas, 3)); alphas = alphas[(alphas > 0)]; alphas = alphas[np.linspace(0, len(alphas) - 1, 14).astype(int)]
prune = []
for a in alphas:
    r = cv_evaluate(build_pipeline(DecisionTreeRegressor(ccp_alpha=a, random_state=SEED), scaler="none"), X, y, splits, "regression"); prune.append({"ccp_alpha": a, "cv_RMSE": r["RMSE"]})
prune = pd.DataFrame(prune); display(prune.round(2)); best_alpha = float(prune.loc[prune.cv_RMSE.idxmin(), "ccp_alpha"])
plt.figure(figsize=(6.5, 3.8)); plt.semilogx(prune.ccp_alpha, prune.cv_RMSE, marker="o"); plt.xlabel("ccp_alpha (pruning strength)"); plt.ylabel("CV RMSE"); plt.title(f"Cost-complexity pruning (best α={best_alpha:g})"); savefig("reg_tree_pruning")

# %%
dt_default = build_pipeline(DecisionTreeRegressor(random_state=SEED), scaler="none")
results["DecisionTree (default, unpruned)"] = cv_evaluate(dt_default, X, y, splits, "regression")
shallow = build_pipeline(DecisionTreeRegressor(max_depth=3, random_state=SEED), scaler="none").fit(X, y)
plt.figure(figsize=(18, 7)); plot_tree(shallow.named_steps["model"], feature_names=list(shallow.named_steps["prep"].get_feature_names_out()), filled=True, rounded=True, fontsize=8, max_depth=3)
plt.title("Representative regression tree (max_depth = 3)"); savefig("reg_tree_visual")
print("Top split features:", shallow.named_steps["prep"].get_feature_names_out()[shallow.named_steps["model"].tree_.feature[:3]])

# %% [markdown]
# ## 3. AdaBoost Regressor — effect of n_estimators & learning_rate, comparison with one tree
# AdaBoost.R2 re-weights the training samples after every weak learner (shallow tree) so the next learner focuses on the largest errors;
# the prediction is the weighted median of the learners.
# %%
grid_rows = []
stages = [10, 25, 50, 100]
for lrate in [0.05, 0.1, 0.5, 1.0]:
    fold_rmse = {n: [] for n in stages}
    for tr, va in splits:
        pp = build_pipeline(AdaBoostRegressor(DecisionTreeRegressor(max_depth=6), n_estimators=max(stages), learning_rate=lrate, random_state=SEED), scaler="none").fit(X.iloc[tr], y.iloc[tr])
        Zv = pp[:-1].transform(X.iloc[va])
        for i, pr_ in enumerate(pp.named_steps["model"].staged_predict(Zv), 1):
            if i in stages: fold_rmse[i].append(np.sqrt(np.mean((y.iloc[va] - pr_) ** 2)))
    for n in stages: grid_rows.append({"learning_rate": lrate, "n_estimators": n, "cv_RMSE": np.mean(fold_rmse[n])})
ada_grid = pd.DataFrame(grid_rows); ada_grid.to_csv(RESULTS_DIR / "reg_adaboost_grid.csv", index=False)
plt.figure(figsize=(7, 4))
for lrate, g in ada_grid.groupby("learning_rate"): plt.plot(g.n_estimators, g.cv_RMSE, marker="o", label=f"lr={lrate}")
plt.axhline(results["DecisionTree (default, unpruned)"]["RMSE"], c="k", ls="--", label="single unpruned tree"); plt.legend(); plt.xlabel("n_estimators"); plt.ylabel("CV RMSE"); plt.title("AdaBoost regressor: n_estimators × learning_rate"); savefig("reg_adaboost_grid")
display(ada_grid.pivot(index="n_estimators", columns="learning_rate", values="cv_RMSE").round(2))

# %% [markdown]
# ## 5a. E06 — tuning of the studied models (GridSearch / RandomizedSearch on the same 5 folds)
# %%
def tune(name, est, space, search="grid", n_iter=12, scaler="none"):
    pipe = build_pipeline(est, scaler=scaler)
    s = (GridSearchCV(pipe, space, cv=splits, scoring="neg_root_mean_squared_error", n_jobs=1) if search == "grid"
         else RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=splits, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1))
    t0 = time.perf_counter(); s.fit(X, y); print(f"{name}: best CV RMSE={-s.best_score_:.2f}  params={s.best_params_}  ({time.perf_counter()-t0:.0f}s)")
    return s

tuned = {}
tuned["LinearRegression"] = tune("Ridge (tuned linear)", Ridge(), {"model__alpha": [0.01, 0.1, 1, 10, 100, 300]}, scaler="standard")
tuned["DecisionTree"] = tune("DecisionTree", DecisionTreeRegressor(random_state=SEED), {"model__max_depth": [6, 8, 10, 12, 15], "model__min_samples_leaf": [1, 3, 5, 10, 20], "model__ccp_alpha": [0, 0.5, 2]})
tuned["AdaBoost"] = tune("AdaBoost", AdaBoostRegressor(DecisionTreeRegressor(), random_state=SEED),
                         {"model__estimator__max_depth": [4, 6, 8], "model__n_estimators": [50, 100, 200], "model__learning_rate": [0.05, 0.1, 0.5, 1.0]}, "random", n_iter=6)

# %%
import joblib
joblib.dump({'tuned': tuned, 'results': results}, RESULTS_DIR / '_tmp_reg_part1.joblib')
print('saved part-1 state')
