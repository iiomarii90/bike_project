"""Metrics, identical cross-validation splits, timing and model-size helpers."""
import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, confusion_matrix, davies_bouldin_score,
                             f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from .config import N_SPLITS, SEED


# ---------------------------------------------------------------------------------------- metrics
def reg_metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, p)}


def clf_metrics(y, pred, proba=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
         "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
         "Specificity": tn / (tn + fp) if (tn + fp) else np.nan}
    if proba is not None:
        m["ROC_AUC"] = roc_auc_score(y, proba)
    return m


def cluster_metrics(Z, labels):
    if len(set(labels)) < 2:
        return {"Silhouette": np.nan, "Davies_Bouldin": np.nan, "Calinski_Harabasz": np.nan}
    return {"Silhouette": silhouette_score(Z, labels), "Davies_Bouldin": davies_bouldin_score(Z, labels),
            "Calinski_Harabasz": calinski_harabasz_score(Z, labels)}


def model_size_kb(model) -> float:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes / 1024


# ------------------------------------------------------------------------------------------ splits
def get_splits(task, X, y, groups, n_splits=N_SPLITS):
    """Return a fixed list of (train_idx, val_idx). The SAME list is reused for every model of a task.
    Day-level groups prevent hours of one day from leaking across folds; classification is stratified."""
    if task == "regression":
        return list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y, groups))


# ---------------------------------------------------------------------------------------- CV loop
def cv_evaluate(estimator, X, y, splits, task, train_filter=None, X_transform=None):
    """Manual cross-validation with identical folds.

    train_filter(X_tr, y_tr) -> boolean mask : rows kept for TRAINING only (validation never filtered).
    Returns mean / std per metric + mean fit & predict time (seconds)."""
    rows = []
    for tr, va in splits:
        Xtr, ytr, Xva, yva = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
        if train_filter is not None:
            keep = np.asarray(train_filter(Xtr, ytr), dtype=bool)
            Xtr, ytr = Xtr[keep], ytr[keep]
        est = clone(estimator)
        t0 = time.perf_counter(); est.fit(Xtr, ytr); fit_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        if task == "regression":
            m = reg_metrics(yva, est.predict(Xva))
        else:
            proba = est.predict_proba(Xva)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(Xva)
            m = clf_metrics(yva, est.predict(Xva), proba)
        m["fit_time"], m["predict_time"] = fit_t, time.perf_counter() - t0
        rows.append(m)
    df = pd.DataFrame(rows)
    out = {}
    for c in df.columns:
        out[c] = df[c].mean()
        out[c + "_std"] = df[c].std()
    return out


def summarize(results: dict, metrics, sort_by=None, ascending=True):
    """results = {name: cv_evaluate output} -> tidy table 'mean ± std'."""
    rows = []
    for name, r in results.items():
        row = {"setting": name}
        for m in metrics:
            row[m] = r[m]
            row[m + " (±std)"] = r[m + "_std"]
        row["fit_time_s"] = r["fit_time"]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("setting")
    return df.sort_values(sort_by, ascending=ascending) if sort_by else df


REG_METRICS = ["MAE", "MSE", "RMSE", "R2"]
CLF_METRICS = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]
