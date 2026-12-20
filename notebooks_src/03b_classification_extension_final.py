# %% [markdown]
# # Notebook 03b — Classification part 2: extension models, default-vs-tuned (E06), final test evaluation, E07, threshold study
# %%
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import roc_curve, auc, ConfusionMatrixDisplay, confusion_matrix
from xgboost import XGBClassifier
import joblib
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["datetime"])
X, y = split_xy(dev); Xt, yt = split_xy(test); groups = make_groups(dev)
THR = demand_threshold(y); yc = pd.Series(to_class_target(y, THR)); ytc = pd.Series(to_class_target(yt, THR))
splits = get_splits("classification", X, yc, groups)
st = joblib.load(RESULTS_DIR / "_tmp_cls_part1.joblib"); tuned, results = st["tuned"], st["results"]
def tune(name, est, space, search="grid", n_iter=8, scaler="none"):
    pipe = build_pipeline(est, scaler=scaler)
    s = (GridSearchCV(pipe, space, cv=splits, scoring="f1", n_jobs=1) if search == "grid" else RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=splits, scoring="f1", random_state=SEED, n_jobs=1))
    t0 = time.perf_counter(); s.fit(X, yc); print(f"{name}: best CV F1={s.best_score_:.4f} params={s.best_params_} ({time.perf_counter()-t0:.0f}s)"); return s

# %% [markdown]
# ## 6. Advanced extension — Random Forest & XGBoost (same folds, same tuning budget type)
# Random Forest: bagging + random feature subsets (variance reduction). XGBoost: gradient-boosted trees with shrinkage, regularisation and second-order gradients.
# %%
tuned["RandomForest"] = tune("RandomForest", RandomForestClassifier(random_state=SEED, n_jobs=1), {"model__n_estimators": [100, 150], "model__max_depth": [12, 18], "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt", 0.5], "model__class_weight": [None, "balanced"]}, "random", n_iter=5)
tuned["XGBoost"] = tune("XGBoost", XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="logloss"), {"model__n_estimators": [200, 400], "model__max_depth": [3, 4, 6], "model__learning_rate": [0.03, 0.06, 0.1], "model__subsample": [0.8, 1.0], "model__colsample_bytree": [0.7, 1.0], "model__scale_pos_weight": [1, 3]}, "random", n_iter=8)

# %% [markdown]
# ## 7. E06 — default vs tuned (same folds)
# %%
defaults = {"LogisticRegression": build_pipeline(LogisticRegression(max_iter=3000)), "DecisionTree": build_pipeline(DecisionTreeClassifier(random_state=SEED), scaler="none"),
            "AdaBoost": build_pipeline(AdaBoostClassifier(random_state=SEED), scaler="none"), "RandomForest": build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1), scaler="none"),
            "XGBoost": build_pipeline(XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist", eval_metric="logloss"), scaler="none")}
comp = {}
for k, p in defaults.items():
    comp[f"{k} | default"] = cv_evaluate(p, X, yc, splits, "classification"); comp[f"{k} | tuned"] = cv_evaluate(tuned[k].best_estimator_, X, yc, splits, "classification")
ct = summarize(comp, CLF_METRICS); display(ct.round(3)); ct.to_csv(RESULTS_DIR / "cls_cv_default_vs_tuned.csv"); save_json({k: str(v.best_params_) for k, v in tuned.items()}, "cls_best_params.json")

# %% [markdown]
# ## 8. Final evaluation on the independent chronological test set
# Thresholds are chosen on **development out-of-fold probabilities only** (F1-maximising), then applied unchanged to the test set.
# %%
rows, probas, thr_dev = [], {}, {}
for k in defaults:
    est = tuned[k].best_estimator_
    oof = cross_val_predict(est, X, yc, cv=splits, method="predict_proba")[:, 1]
    ths = np.linspace(.05, .95, 91); f1s = [f1_score(yc, (oof >= t_).astype(int)) for t_ in ths]; thr_dev[k] = float(ths[int(np.argmax(f1s))])
    est.fit(X, yc); t0 = time.perf_counter(); pr_ = est.predict_proba(Xt)[:, 1]; inf = time.perf_counter() - t0; probas[k] = pr_
    for tag, t_ in [("thr=0.50", .5), (f"thr={thr_dev[k]:.2f} (dev-F1-opt)", thr_dev[k])]:
        m = clf_metrics(ytc, (pr_ >= t_).astype(int), pr_); m.update({"model": k, "threshold": tag, "fit_time_s": comp[f"{k} | tuned"]["fit_time"], "inference_ms_per_1000": inf / len(Xt) * 1e6, "size_KB": model_size_kb(est)}); rows.append(m)
    joblib.dump(est, MODEL_DIR / f"cls_{k}.joblib")
final = pd.DataFrame(rows).set_index(["model", "threshold"]); display(final.round(3)); final.to_csv(RESULTS_DIR / "cls_test_results.csv")
save_json({"high_demand_threshold_count": THR, "model_thresholds_dev": thr_dev}, "cls_thresholds.json")

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
for k, p in probas.items():
    f, t_, _ = roc_curve(ytc, p); ax[0].plot(f, t_, label=f"{k} (AUC={auc(f, t_):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC curves — independent test set"); ax[0].legend()
bk = final.xs("thr=0.50", level="threshold").F1.idxmax()
ConfusionMatrixDisplay(confusion_matrix(ytc, (probas[bk] >= .5).astype(int)), display_labels=["low", "high"]).plot(ax=ax[1], colorbar=False, values_format="d"); ax[1].set_title(f"Confusion matrix — {bk} (test, thr=0.5)"); ax[1].grid(False)
savefig("cls_test_roc_confusion")
fig, axs = plt.subplots(1, 5, figsize=(22, 3.8))
for a, (k, p) in zip(axs, probas.items()):
    ConfusionMatrixDisplay(confusion_matrix(ytc, (p >= .5).astype(int)), display_labels=["low", "high"]).plot(ax=a, colorbar=False, values_format="d"); a.set_title(k); a.grid(False)
savefig("cls_test_confusions")

# %% [markdown]
# ## 9. Distribution shift note
# The test period (Aug–Dec 2012) has **43 %** high-demand hours versus **25 %** in the development set (demand grew in 2012, the threshold is an absolute count).
# Tree-based models trained on the earlier, lower-demand period under-predict the extra high-demand hours (recall falls to 0.77–0.87) while the linear model, which extrapolates the trend, over-predicts (high recall, lower precision). Drift is analysed in notebook 06; the threshold study below shows the precision/recall trade-off on the test set.
# %%
sw = pd.DataFrame([{"threshold": t_, **{k: v for k, v in clf_metrics(ytc, (probas[bk] >= t_).astype(int)).items() if k in ("Precision", "Recall", "F1", "Specificity")}} for t_ in np.linspace(.05, .95, 19)])
display(sw.round(3)); sw.set_index("threshold")[["Precision", "Recall", "F1"]].plot(figsize=(7, 3.8), marker="o"); plt.title(f"Test-set threshold trade-off — {bk}"); savefig("cls_test_threshold")

# %% [markdown]
# ## 10. E07 — single Decision Tree vs AdaBoost (classification)
# %%
e07_cv = summarize({"DecisionTree | tuned": comp["DecisionTree | tuned"], "AdaBoost | tuned": comp["AdaBoost | tuned"]}, ["F1", "ROC_AUC", "Recall"]); display(e07_cv.round(3)); e07_cv.to_csv(RESULTS_DIR / "E07_classification_cv.csv")
e07 = final.xs("thr=0.50", level="threshold").loc[["DecisionTree", "AdaBoost"], ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "fit_time_s", "size_KB"]]; display(e07.round(3)); e07.to_csv(RESULTS_DIR / "E07_classification_test.csv")
ada = tuned["AdaBoost"].best_estimator_; Zt = ada[:-1].transform(Xt)
stg = [f1_score(ytc, p_) for p_ in ada.named_steps["model"].staged_predict(Zt)]
plt.figure(figsize=(6, 3.6)); plt.plot(stg); plt.xlabel("n_estimators"); plt.ylabel("test F1"); plt.title("AdaBoost classifier: convergence on test"); savefig("cls_convergence")
xg = tuned["XGBoost"].best_estimator_; fi = pd.Series(xg.named_steps["model"].feature_importances_, index=xg.named_steps["prep"].get_feature_names_out()).sort_values().tail(15)
fi.plot.barh(figsize=(7, 4.5), color="#4C78A8"); plt.title("XGBoost classifier — feature importance (top 15)"); savefig("cls_xgb_importance")
