# %% [markdown]
# # Notebook 03 — Classification: `high_demand` (count ≥ 75th percentile of the development set)
# Part 1: Logistic Regression, Decision Tree, AdaBoost (+ class-imbalance study, threshold discussion, tuning).
# Folds: 5-fold **StratifiedGroupKFold** (stratified by class, grouped by day), identical for every model.
# Binary task → precision/recall/F1 are for the *positive* (high-demand) class; no multi-class averaging is needed.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import roc_curve, auc, precision_recall_curve, ConfusionMatrixDisplay, confusion_matrix
import joblib
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["datetime"])
X, y = split_xy(dev); Xt, yt = split_xy(test); groups = make_groups(dev)
THR = demand_threshold(y); yc = pd.Series(to_class_target(y, THR)); ytc = pd.Series(to_class_target(yt, THR))
splits = get_splits("classification", X, yc, groups)
print(f"threshold count>={THR:.0f} | dev positives {yc.mean():.3f} | test positives {ytc.mean():.3f} | fold positive rates", [round(yc.iloc[v].mean(), 3) for _, v in splits])
results = {}

# %% [markdown]
# ## 1. Class imbalance (25 % positives) — none vs `class_weight='balanced'`
# %%
imb = {"LogReg | no weighting": cv_evaluate(build_pipeline(LogisticRegression(max_iter=3000)), X, yc, splits, "classification"),
       "LogReg | class_weight=balanced": cv_evaluate(build_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced")), X, yc, splits, "classification"),
       "Tree(d=8) | no weighting": cv_evaluate(build_pipeline(DecisionTreeClassifier(max_depth=8, random_state=SEED), scaler="none"), X, yc, splits, "classification"),
       "Tree(d=8) | class_weight=balanced": cv_evaluate(build_pipeline(DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED), scaler="none"), X, yc, splits, "classification")}
t = summarize(imb, CLF_METRICS); display(t.round(3)); t.to_csv(RESULTS_DIR / "cls_imbalance.csv")

# %% [markdown]
# ## 2. Logistic Regression — probabilities, confusion matrix, ROC, decision threshold
# P(high demand | x) = σ(β₀ + βᵀx), fitted by minimising the (L2-regularised) log-loss. The default decision rule "predict 1 if p ≥ 0.5" is only
# optimal when both error types cost the same; for fleet planning a **missed high-demand hour (FN)** is more costly than an unneeded rebalancing (FP),
# so the threshold is a business decision (the app lets the user move it).
# %%
lg = build_pipeline(LogisticRegression(max_iter=3000))
oof_p = cross_val_predict(lg, X, yc, cv=splits, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(yc, oof_p); pr, rc, th = precision_recall_curve(yc, oof_p)
ths = np.linspace(.05, .95, 91)
sweep = pd.DataFrame([{"threshold": t_, **{k: v for k, v in clf_metrics(yc, (oof_p >= t_).astype(int)).items() if k in ("Precision", "Recall", "F1", "Specificity")}} for t_ in ths])
best_t = float(sweep.loc[sweep.F1.idxmax(), "threshold"])
fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
ax[0].hist(oof_p[yc == 0], bins=40, alpha=.6, label="low demand"); ax[0].hist(oof_p[yc == 1], bins=40, alpha=.6, label="high demand"); ax[0].set_title("Predicted probabilities (out-of-fold)"); ax[0].set_xlabel("P(high demand)"); ax[0].legend()
ax[1].plot(fpr, tpr, label=f"AUC={auc(fpr, tpr):.3f}"); ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate"); ax[1].set_title("ROC curve"); ax[1].legend()
ConfusionMatrixDisplay(confusion_matrix(yc, (oof_p >= .5).astype(int)), display_labels=["low", "high"]).plot(ax=ax[2], colorbar=False, values_format="d"); ax[2].set_title("Confusion matrix (thr=0.5)"); ax[2].grid(False)
for c in ["Precision", "Recall", "F1"]: ax[3].plot(sweep.threshold, sweep[c], label=c)
ax[3].axvline(best_t, ls="--", c="k"); ax[3].set_title(f"Threshold sweep (F1-max at {best_t:.2f})"); ax[3].set_xlabel("decision threshold"); ax[3].legend()
savefig("cls_logreg_diagnostics"); print("F1-optimal threshold on development OOF:", best_t)
display(sweep.iloc[[9, 19, 29, 39, 49, 59, 69]].round(3)); save_json({"logreg_best_threshold_dev": best_t}, "cls_threshold_logreg.json")
results["LogisticRegression (default)"] = cv_evaluate(lg, X, yc, splits, "classification")
coef = pd.Series(lg.fit(X, yc).named_steps["model"].coef_[0], index=lg.named_steps["prep"].get_feature_names_out()).sort_values()
display(pd.concat([coef.head(6), coef.tail(6)]).round(2).to_frame("log-odds coefficient"))

# %% [markdown]
# ## 3. Decision Tree Classifier — depth, pruning, over-fitting, tree visual
# %%
rows = []
for d in [2, 3, 4, 5, 6, 8, 10, 12, 16, None]:
    pipe = build_pipeline(DecisionTreeClassifier(max_depth=d, random_state=SEED), scaler="none"); r = cv_evaluate(pipe, X, yc, splits, "classification")
    fit = pipe.fit(X, yc); rows.append({"max_depth": "None" if d is None else d, "train_F1": f1_score(yc, fit.predict(X)), "cv_F1": r["F1"], "cv_F1_std": r["F1_std"], "n_leaves": fit.named_steps["model"].get_n_leaves()})
dd = pd.DataFrame(rows); display(dd.round(3)); dd.to_csv(RESULTS_DIR / "cls_tree_depth.csv", index=False)
plt.figure(figsize=(7, 4)); plt.plot(dd.max_depth.astype(str), dd.train_F1, marker="o", label="train F1"); plt.plot(dd.max_depth.astype(str), dd.cv_F1, marker="o", label="CV F1"); plt.legend(); plt.xlabel("max_depth"); plt.ylabel("F1"); plt.title("Decision-tree classifier: over-fitting with depth"); savefig("cls_tree_depth")
Zd = build_pipeline(DecisionTreeClassifier(), scaler="none").fit(X, yc)[:-1].transform(X)
alphas = np.unique(np.round(DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(Zd, yc).ccp_alphas, 4)); alphas = alphas[alphas > 0]; alphas = alphas[np.linspace(0, len(alphas) - 1, 12).astype(int)]
pr_rows = [{"ccp_alpha": a, "cv_F1": cv_evaluate(build_pipeline(DecisionTreeClassifier(ccp_alpha=a, random_state=SEED), scaler="none"), X, yc, splits, "classification")["F1"]} for a in alphas]
pr_df = pd.DataFrame(pr_rows); display(pr_df.round(4))
plt.figure(figsize=(6.5, 3.8)); plt.semilogx(pr_df.ccp_alpha, pr_df.cv_F1, marker="o"); plt.xlabel("ccp_alpha"); plt.ylabel("CV F1"); plt.title("Cost-complexity pruning (classifier)"); savefig("cls_tree_pruning")
sh = build_pipeline(DecisionTreeClassifier(max_depth=3, random_state=SEED), scaler="none").fit(X, yc)
plt.figure(figsize=(18, 7)); plot_tree(sh.named_steps["model"], feature_names=list(sh.named_steps["prep"].get_feature_names_out()), class_names=["low", "high"], filled=True, rounded=True, fontsize=8); plt.title("Representative classification tree (max_depth = 3)"); savefig("cls_tree_visual")
results["DecisionTree (default, unpruned)"] = cv_evaluate(build_pipeline(DecisionTreeClassifier(random_state=SEED), scaler="none"), X, yc, splits, "classification")

# %% [markdown]
# ## 4. AdaBoost Classifier — n_estimators × learning_rate (SAMME) vs a single tree
# %%
stages = [10, 25, 50, 100]; rows = []
for lrate in [0.05, 0.1, 0.5, 1.0]:
    fs = {n: [] for n in stages}
    for tr, va in splits:
        pp = build_pipeline(AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=max(stages), learning_rate=lrate, random_state=SEED), scaler="none").fit(X.iloc[tr], yc.iloc[tr])
        Zv = pp[:-1].transform(X.iloc[va])
        for i, pd_ in enumerate(pp.named_steps["model"].staged_predict(Zv), 1):
            if i in stages: fs[i].append(f1_score(yc.iloc[va], pd_))
    rows += [{"learning_rate": lrate, "n_estimators": n, "cv_F1": np.mean(fs[n])} for n in stages]
ag = pd.DataFrame(rows); ag.to_csv(RESULTS_DIR / "cls_adaboost_grid.csv", index=False); display(ag.pivot(index="n_estimators", columns="learning_rate", values="cv_F1").round(3))
plt.figure(figsize=(7, 4))
for l_, g in ag.groupby("learning_rate"): plt.plot(g.n_estimators, g.cv_F1, marker="o", label=f"lr={l_}")
plt.axhline(results["DecisionTree (default, unpruned)"]["F1"], c="k", ls="--", label="single unpruned tree"); plt.legend(); plt.xlabel("n_estimators"); plt.ylabel("CV F1"); plt.title("AdaBoost classifier: n_estimators × learning_rate"); savefig("cls_adaboost_grid")

# %% [markdown]
# ## 5a. E06 — tuning of the studied models (same stratified-group folds, scoring = F1)
# %%
def tune(name, est, space, search="grid", n_iter=8, scaler="none"):
    pipe = build_pipeline(est, scaler=scaler)
    s = (GridSearchCV(pipe, space, cv=splits, scoring="f1", n_jobs=1) if search == "grid" else RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=splits, scoring="f1", random_state=SEED, n_jobs=1))
    t0 = time.perf_counter(); s.fit(X, yc); print(f"{name}: best CV F1={s.best_score_:.4f} params={s.best_params_} ({time.perf_counter()-t0:.0f}s)"); return s
tuned = {}
tuned["LogisticRegression"] = tune("LogisticRegression", LogisticRegression(max_iter=3000), {"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]}, scaler="standard")
tuned["DecisionTree"] = tune("DecisionTree", DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [5, 8, 10, 12], "model__min_samples_leaf": [1, 5, 10, 20], "model__class_weight": [None, "balanced"]})
tuned["AdaBoost"] = tune("AdaBoost", AdaBoostClassifier(DecisionTreeClassifier(), random_state=SEED), {"model__estimator__max_depth": [2, 3, 5], "model__n_estimators": [50, 100], "model__learning_rate": [0.1, 0.5, 1.0]}, "random", n_iter=5)
joblib.dump({"tuned": tuned, "results": results}, RESULTS_DIR / "_tmp_cls_part1.joblib")
