# %% [markdown]
# # Notebook 06 — Optional bonus challenges
# Implemented & evidenced here (each goes beyond the mandatory requirements):
# 1. **Explainable AI** (SHAP – global & individual explanations)
# 2. **Automatic model selection** (best candidate chosen by a defined validation metric on identical folds, saved to `models/registry.json`)
# 3. **Robustness testing** (missing values / noise / extreme inputs at several severities vs clean inputs)
# 4. **Dynamic decision threshold** (precision / recall / confusion matrix vs threshold on labelled evaluation data — also interactive in the app)
# 5. **Model monitoring / data drift** (PSI + KS tests, performance drift, alert criteria)
# 6. **REST API** (`src/bikeml/api.py`, FastAPI; demonstrated in `tests/test_api.py`)
# %%
import joblib, shap
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from scipy.stats import ks_2samp
dev = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"]); test = pd.read_csv(DATA_PROCESSED / "test.csv", parse_dates=["datetime"])
X, y = split_xy(dev); Xt, yt = split_xy(test); THR = json.load(open(RESULTS_DIR / "cls_thresholds.json"))["high_demand_threshold_count"]; ytc = pd.Series(to_class_target(yt, THR)); yc = pd.Series(to_class_target(y, THR))
reg = {k: joblib.load(MODEL_DIR / f"reg_{k}.joblib") for k in ["LinearRegression", "DecisionTree", "AdaBoost", "RandomForest", "XGBoost"]}
cls = {k: joblib.load(MODEL_DIR / f"cls_{k}.joblib") for k in ["LogisticRegression", "DecisionTree", "AdaBoost", "RandomForest", "XGBoost"]}

# %% [markdown]
# ## B1. Automatic model selection
# Rule: among **tuned** candidates evaluated on the *same* 5 folds, choose the lowest CV-RMSE (regression) / highest CV-F1 (classification). The test set is not consulted. The choice is saved as `models/registry.json` and loaded by the app/API.
# %%
rt = pd.read_csv(RESULTS_DIR / "reg_cv_default_vs_tuned.csv"); rt = rt[rt.setting.str.endswith("tuned")]
ct = pd.read_csv(RESULTS_DIR / "cls_cv_default_vs_tuned.csv"); ct = ct[ct.setting.str.endswith("tuned")]
best_r = rt.loc[rt.RMSE.idxmin(), "setting"].split(" | ")[0]; best_c = ct.loc[ct.F1.idxmax(), "setting"].split(" | ")[0]
th = json.load(open(RESULTS_DIR / "cls_thresholds.json"))
registry = {"regression": {"selected": best_r, "criterion": "lowest 5-fold CV RMSE (tuned candidates, identical folds)", "candidates": rt.set_index(rt.setting.str.split(" | ").str[0])["RMSE"].round(3).to_dict()},
            "classification": {"selected": best_c, "criterion": "highest 5-fold CV F1 (tuned candidates, identical stratified-group folds)", "candidates": ct.set_index(ct.setting.str.split(" | ").str[0])["F1"].round(3).to_dict(), "default_threshold": 0.5, "model_thresholds_dev": th["model_thresholds_dev"]},
            "clustering": {"selected": "KMeans", "file": "cluster_KMeans.joblib"}, "high_demand_threshold_count": THR}
(MODEL_DIR / "registry.json").write_text(json.dumps(registry, indent=2)); print(json.dumps(registry, indent=1))

# %% [markdown]
# ## B2. Explainable AI — SHAP
# TreeExplainer for the selected XGBoost models: **global** feature effects (mean |SHAP|, beeswarm) and **individual** explanations (waterfall) for one rush-hour and one night-time record of the test set.
# %%
def shap_setup(pipe, Xs):
    Z = pipe[:-1].transform(Xs); names = list(pipe.named_steps["prep"].get_feature_names_out())
    return shap.TreeExplainer(pipe.named_steps["model"]), pd.DataFrame(Z, columns=names)
rs = np.random.RandomState(SEED).choice(len(Xt), 1200, replace=False); Xs = Xt.iloc[rs]
exp_r, Zs = shap_setup(reg["XGBoost"], Xs); sv = exp_r(Zs)
plt.figure(); shap.plots.bar(sv, max_display=12, show=False); plt.title("Regression (XGBoost): global importance — mean |SHAP| (rentals)"); savefig("shap_reg_bar")
plt.figure(); shap.plots.beeswarm(sv, max_display=12, show=False); plt.title("Regression: SHAP beeswarm"); savefig("shap_reg_beeswarm")
rush = int(np.where((Xs.datetime.dt.hour.values == 17) & (Xs.workingday.values == 1))[0][0]); night = int(np.where(Xs.datetime.dt.hour.values == 3)[0][0])
for nm, i in [("rush", rush), ("night", night)]:
    plt.figure(); shap.plots.waterfall(sv[i], max_display=9, show=False); plt.title(f"Individual explanation — {Xs.datetime.iloc[i]} (pred {reg['XGBoost'].predict(Xs.iloc[[i]])[0]:.0f}, actual {yt.iloc[rs[i]]:.0f})", fontsize=9); savefig(f"shap_reg_waterfall_{nm}")
exp_c, Zc = shap_setup(cls["XGBoost"], Xs); svc = exp_c(Zc)
plt.figure(); shap.plots.bar(svc, max_display=12, show=False); plt.title("Classification (XGBoost): mean |SHAP| (log-odds of high demand)"); savefig("shap_cls_bar")
plt.figure(); shap.plots.waterfall(svc[rush], max_display=9, show=False); plt.title("Individual explanation (classification) — rush-hour record", fontsize=9); savefig("shap_cls_waterfall_rush")
top = pd.Series(np.abs(sv.values).mean(0), index=Zs.columns).sort_values(ascending=False).head(10); display(top.round(1).to_frame("mean |SHAP|")); save_json(top.to_dict(), "shap_top.json")

# %% [markdown]
# ## B3. Robustness testing — missing values, noise, extreme inputs (several severities)
# Perturbations are applied to the **test inputs only** (models unchanged) and compared with clean inputs. 5 random repetitions per severity.
# %%
def perturb(Xin, kind, level, seed):
    r = np.random.RandomState(seed); Xp = Xin.copy(); cols = ["temp", "atemp", "humidity", "windspeed"]
    if kind == "missing":
        for c in cols: Xp.loc[r.rand(len(Xp)) < level, c] = np.nan
    elif kind == "noise":
        for c in cols: Xp[c] = Xp[c] + r.normal(0, level * Xin[c].std(), len(Xp))
        Xp["humidity"] = Xp["humidity"].clip(1, 100); Xp["windspeed"] = Xp["windspeed"].clip(0.1, None)
    elif kind == "extreme":
        m = r.rand(len(Xp)) < level; Xp.loc[m, "temp"] = r.choice([-5, 45], m.sum()); Xp.loc[m, "atemp"] = Xp.loc[m, "temp"] + 2; Xp.loc[m, "windspeed"] = r.uniform(45, 60, m.sum()); Xp.loc[m, "humidity"] = r.choice([5, 100], m.sum())
    return Xp
levels = {"missing": [0, .05, .1, .2, .4], "noise": [0, .1, .25, .5, 1.0], "extreme": [0, .02, .05, .1, .2]}
rows = []
for kind, lv in levels.items():
    for L in lv:
        for rep in range(1 if L == 0 else 5):
            Xp = perturb(Xt, kind, L, rep)
            for k in ["LinearRegression", "DecisionTree", "XGBoost"]: rows.append({"kind": kind, "level": L, "task": "regression", "model": k, "RMSE": reg_metrics(yt, np.clip(reg[k].predict(Xp), 0, None))["RMSE"]})
            for k in ["LogisticRegression", "DecisionTree", "XGBoost"]: rows.append({"kind": kind, "level": L, "task": "classification", "model": k, "F1": f1_score(ytc, cls[k].predict(Xp))})
rb = pd.DataFrame(rows).groupby(["task", "model", "kind", "level"]).mean(numeric_only=True).reset_index(); rb.to_csv(RESULTS_DIR / "B3_robustness.csv", index=False)
fig, ax = plt.subplots(2, 3, figsize=(16, 7))
for j, kind in enumerate(levels):
    for i, (task, met) in enumerate([("regression", "RMSE"), ("classification", "F1")]):
        for k, g in rb[(rb.kind == kind) & (rb.task == task)].groupby("model"): ax[i, j].plot(g.level, g[met], marker="o", label=k)
        ax[i, j].set_title(f"{task}: {kind} (severity →)"); ax[i, j].set_xlabel("severity"); ax[i, j].set_ylabel(met); ax[i, j].legend(fontsize=7)
savefig("B3_robustness")
base = rb[rb.level == 0].groupby(["task", "model"]).mean(numeric_only=True); worst = rb.sort_values("level").groupby(["task", "model", "kind"]).last().reset_index()
display(worst[["task", "model", "kind", "level", "RMSE", "F1"]].round(3))

# %% [markdown]
# ## B4. Dynamic decision threshold (labelled evaluation data = independent test set, selected classifier)
# %%
bk = registry["classification"]["selected"]; pr = cls[bk].predict_proba(Xt)[:, 1]
rows = [{"threshold": t_, **clf_metrics(ytc, (pr >= t_).astype(int))} for t_ in [.2, .3, .4, .5, .6, .7, .8]]; dth = pd.DataFrame(rows).set_index("threshold"); display(dth.round(3)); dth.to_csv(RESULTS_DIR / "B4_dynamic_threshold.csv")
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for a, t_ in zip(ax, [.2, .5, .7, .8]):
    ConfusionMatrixDisplay(confusion_matrix(ytc, (pr >= t_).astype(int)), display_labels=["low", "high"]).plot(ax=a, colorbar=False, values_format="d"); a.set_title(f"{bk}: threshold {t_}"); a.grid(False)
savefig("B4_threshold_confusions")

# %% [markdown]
# ## B5. Model monitoring / data drift
# Reference = development period; monitored = test period (Aug–Dec 2012), split in monthly windows. **Alert criteria:** PSI > 0.25 (major shift) or KS p < 0.01 for any input feature;
# regression RMSE > 1.25 × reference CV RMSE, or classification positive-rate change > 10 pts.
# %%
def psi(a, b, bins=10):
    q = np.unique(np.quantile(a.dropna(), np.linspace(0, 1, bins + 1))); q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a.dropna(), q)[0] / a.notna().sum() + 1e-6; pb = np.histogram(b.dropna(), q)[0] / b.notna().sum() + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))
feat = dev[["temp", "atemp", "humidity", "windspeed"]].assign(hour=dev.datetime.dt.hour, workingday=dev.workingday); ft = test[["temp", "atemp", "humidity", "windspeed"]].assign(hour=test.datetime.dt.hour, workingday=test.workingday)
drift = pd.DataFrame({c: {"PSI": psi(feat[c], ft[c]), "KS_stat": ks_2samp(feat[c], ft[c]).statistic, "KS_p": ks_2samp(feat[c], ft[c]).pvalue} for c in feat}).T
drift["alert"] = (drift.PSI > .25) | (drift.KS_p < .01); display(drift.round(4)); drift.to_csv(RESULTS_DIR / "B5_feature_drift.csv")
ref_rmse = float(rt.loc[rt.setting.str.startswith(registry["regression"]["selected"]), "RMSE"].iloc[0])
test["month"] = test.datetime.dt.to_period("M").astype(str); pr_reg = reg[registry["regression"]["selected"]].predict(Xt); pc_ = cls[bk].predict_proba(Xt)[:, 1]
mon = pd.DataFrame([{"window": m, "n": int(g.sum()), "RMSE": reg_metrics(yt[g], pr_reg[g.values])["RMSE"], "mean_count_actual": yt[g].mean(), "positive_rate": ytc[g].mean(), "F1": f1_score(ytc[g], (pc_[g.values] >= .5).astype(int))} for m, g in [(m, test.month == m) for m in sorted(test.month.unique())]])
mon["RMSE_alert"] = mon.RMSE > 1.25 * ref_rmse; mon["pos_rate_alert"] = (mon.positive_rate - float(yc.mean())).abs() > .10; display(mon.round(3)); mon.to_csv(RESULTS_DIR / "B5_monitoring_windows.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8)); ax[0].bar(drift.index, drift.PSI); ax[0].axhline(.25, c="r", ls="--"); ax[0].set_title("Feature PSI (dev → test), alert > 0.25")
ax[1].plot(mon.window, mon.RMSE, marker="o"); ax[1].axhline(1.25 * ref_rmse, c="r", ls="--", label="alert level"); ax[1].set_title("Monthly RMSE (selected regressor)"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)
ax[2].plot(mon.window, mon.positive_rate, marker="o", label="test positive rate"); ax[2].axhline(float(yc.mean()), c="k", ls=":", label="dev positive rate"); ax[2].axhline(float(yc.mean()) + .1, c="r", ls="--"); ax[2].legend(); ax[2].set_title("High-demand share per month"); ax[2].tick_params(axis="x", rotation=30)
savefig("B5_drift")
save_json({"reference_cv_rmse": ref_rmse, "alerts": {"features": [c for c in drift.index if drift.loc[c, "alert"]], "rmse_months": mon.loc[mon.RMSE_alert, "window"].tolist(), "positive_rate_months": mon.loc[mon.pos_rate_alert, "window"].tolist()}}, "B5_alerts.json")
