# %% [markdown]
# # Notebook 02b — Regression part 2: extension models, default-vs-tuned (E06), final test evaluation, E07
# Continues notebook 02 (tuned Ridge/Tree/AdaBoost are loaded from part 1; split in two to keep each run short).
# %%
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBRegressor
import joblib
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["datetime"])
X, y = split_xy(dev); Xt, yt = split_xy(test); groups = make_groups(dev)
splits = get_splits("regression", X, y, groups)
st = joblib.load(RESULTS_DIR / "_tmp_reg_part1.joblib"); tuned, results = st["tuned"], st["results"]
fitted = {}
# %% [markdown]
# ## 4. Advanced extension — Random Forest & XGBoost
# * **Random Forest** = bagging of deep, de-correlated trees (bootstrap rows + random feature subsets) → variance reduction.
# * **XGBoost** = gradient boosting: each tree fits the *gradient* of the loss of the current ensemble, with shrinkage, L1/L2 regularisation and second-order information.
# They are compared under the **same folds**, same preprocessing and the same tuning budget as the studied models.


# %%
def tune(name, est, space, search="grid", n_iter=12, scaler="none"):
    pipe = build_pipeline(est, scaler=scaler)
    s = (GridSearchCV(pipe, space, cv=splits, scoring="neg_root_mean_squared_error", n_jobs=1) if search == "grid"
         else RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=splits, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1))
    t0 = time.perf_counter(); s.fit(X, y); print(f"{name}: best CV RMSE={-s.best_score_:.2f}  params={s.best_params_}  ({time.perf_counter()-t0:.0f}s)")
    return s


tuned["RandomForest"] = tune("RandomForest", RandomForestRegressor(random_state=SEED, n_jobs=1),
                             {"model__n_estimators": [100, 150], "model__max_depth": [12, 18], "model__min_samples_leaf": [1, 3], "model__max_features": [0.3, 0.5, 0.8]}, "random", n_iter=5)
tuned["XGBoost"] = tune("XGBoost", XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist"),
                        {"model__n_estimators": [200, 400], "model__max_depth": [3, 4, 6], "model__learning_rate": [0.03, 0.06, 0.1], "model__subsample": [0.8, 1.0], "model__colsample_bytree": [0.7, 1.0]}, "random", n_iter=8)

# %% [markdown]
# ## 5. E06 — default vs tuned (same folds)
# %%
default_models = {
    "LinearRegression": build_pipeline(LinearRegression()),
    "DecisionTree": build_pipeline(DecisionTreeRegressor(random_state=SEED), scaler="none"),
    "AdaBoost": build_pipeline(AdaBoostRegressor(random_state=SEED), scaler="none"),
    "RandomForest": build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=1), scaler="none"),
    "XGBoost": build_pipeline(XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist"), scaler="none"),
}
comp = {}
for k, pipe in default_models.items():
    comp[f"{k} | default"] = cv_evaluate(pipe, X, y, splits, "regression")
    comp[f"{k} | tuned"] = cv_evaluate(tuned[k].best_estimator_, X, y, splits, "regression")
cv_table = summarize(comp, REG_METRICS); display(cv_table.round(3)); cv_table.to_csv(RESULTS_DIR / "reg_cv_default_vs_tuned.csv")
save_json({k: str(v.best_params_) for k, v in tuned.items()}, "reg_best_params.json")

# %% [markdown]
# ## 6. Final evaluation on the independent chronological test set (models selected on CV only)
# Each model is refit on the whole development set with its CV-selected hyper-parameters.
# %%
final_rows, test_pred = [], {}
for k in ["LinearRegression", "DecisionTree", "AdaBoost", "RandomForest", "XGBoost"]:
    est = tuned[k].best_estimator_.fit(X, y)
    t0 = time.perf_counter(); p_ = est.predict(Xt); inf = time.perf_counter() - t0
    test_pred[k] = p_
    m = reg_metrics(yt, np.clip(p_, 0, None)); m.update({"model": k, "fit_time_s": comp[f"{k} | tuned"]["fit_time"], "inference_ms_per_1000": inf / len(Xt) * 1e6, "size_KB": model_size_kb(est)})
    final_rows.append(m); joblib.dump(est, MODEL_DIR / f"reg_{k}.joblib")
final = pd.DataFrame(final_rows).set_index("model"); display(final.round(3)); final.to_csv(RESULTS_DIR / "reg_test_results.csv")
# log-target linear variant (kept for the application as an additional option)
lrl = build_pipeline(TransformedTargetRegressor(Ridge(alpha=tuned["LinearRegression"].best_params_["model__alpha"]), func=np.log1p, inverse_func=np.expm1)).fit(X, y)
m = reg_metrics(yt, lrl.predict(Xt)); print("Ridge (log1p target) TEST:", {k: round(v, 3) for k, v in m.items()})
joblib.dump(lrl, MODEL_DIR / "reg_LinearRegression_log.joblib")

# %%
fig, ax = plt.subplots(1, 5, figsize=(22, 4.2), sharey=True)
for a, k in zip(ax, test_pred):
    a.scatter(yt, test_pred[k], s=4, alpha=.35); a.plot([0, yt.max()], [0, yt.max()], "r--"); a.set_title(f"{k}\nR²={final.loc[k, 'R2']:.3f}"); a.set_xlabel("actual")
ax[0].set_ylabel("predicted"); savefig("reg_test_pred_vs_actual")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
bk = final.RMSE.idxmin(); rr = yt - test_pred[bk]
ax[0].scatter(test_pred[bk], rr, s=5, alpha=.4); ax[0].axhline(0, c="r"); ax[0].set_title(f"Residuals vs predicted — {bk} (test)"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("residual")
ax[1].hist(rr, bins=60, color="#54A24B"); ax[1].set_title("Residual distribution (test)"); savefig("reg_test_residuals")
ts = pd.DataFrame({"dt": test.datetime, "actual": yt, "pred": test_pred[bk]}).set_index("dt").loc["2012-10-01":"2012-10-07"]
ts.plot(figsize=(12, 3.6)); plt.title(f"One test week: actual vs {bk}"); plt.ylabel("rentals"); savefig("reg_test_week")

# %% [markdown]
# ## 7. E07 — single Decision Tree vs AdaBoost (regression, same folds & same test set)
# %%
e07 = final.loc[["DecisionTree", "AdaBoost"], ["MAE", "RMSE", "R2", "fit_time_s", "inference_ms_per_1000", "size_KB"]]
e07_cv = summarize({"DecisionTree | tuned": comp["DecisionTree | tuned"], "AdaBoost | tuned": comp["AdaBoost | tuned"]}, ["RMSE", "R2"])
display(e07_cv.round(3)); display(e07.round(3)); e07.to_csv(RESULTS_DIR / "E07_regression_test.csv"); e07_cv.to_csv(RESULTS_DIR / "E07_regression_cv.csv")

# convergence behaviour of boosting: staged predictions on test
ada = tuned["AdaBoost"].best_estimator_; Zt = ada[:-1].transform(Xt)
stage = [np.sqrt(np.mean((yt - p_) ** 2)) for p_ in ada.named_steps["model"].staged_predict(Zt)]
xgb = tuned["XGBoost"].best_estimator_; Ztx = xgb[:-1].transform(Xt)
ev = XGBRegressor(**{k: v for k, v in xgb.named_steps["model"].get_params().items() if v is not None}, eval_metric="rmse"); ev.fit(xgb[:-1].transform(X), y, eval_set=[(xgb[:-1].transform(X), y), (Ztx, yt)], verbose=False)
h = ev.evals_result()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax[0].plot(stage); ax[0].set_title("AdaBoost: test RMSE vs #estimators"); ax[0].set_xlabel("n_estimators"); ax[0].set_ylabel("RMSE")
ax[1].plot(h["validation_0"]["rmse"], label="train"); ax[1].plot(h["validation_1"]["rmse"], label="test"); ax[1].legend(); ax[1].set_title("XGBoost: convergence"); ax[1].set_xlabel("boosting round"); savefig("reg_convergence")
fi = pd.Series(xgb.named_steps["model"].feature_importances_, index=xgb.named_steps["prep"].get_feature_names_out()).sort_values().tail(15)
fi.plot.barh(figsize=(7, 4.5), color="#4C78A8"); plt.title("XGBoost feature importance (gain, top 15)"); savefig("reg_xgb_importance")
