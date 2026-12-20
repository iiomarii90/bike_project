"""Inference service: input validation -> saved preprocessing pipeline -> saved model -> user-facing results.

Used by the Streamlit app, the FastAPI service and the tests. No re-training happens here: every model is a
fully fitted scikit-learn Pipeline (cleaning + feature engineering + preprocessing + estimator) loaded from disk."""
import json
from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, RESULTS_DIR, RAW_FEATURES, LEAKY_COLUMNS, TARGET, DATA_PROCESSED

NUMERIC_COLS = RAW_FEATURES[1:]
# plausible range of each input (hard limits = physically impossible -> treated as missing & reported)
HARD_RANGE = {"temp": (-30, 55), "atemp": (-30, 55), "humidity": (0.0001, 100), "windspeed": (0, 120)}
VALID_CODES = {"season": [1, 2, 3, 4], "holiday": [0, 1], "workingday": [0, 1], "weather": [1, 2, 3, 4]}
TRAIN_START, TRAIN_END = pd.Timestamp("2011-01-01"), pd.Timestamp("2012-12-31")


class InputError(ValueError):
    """Raised when the whole input is unusable (e.g. missing required columns)."""


@dataclass
class Validation:
    data: pd.DataFrame                    # rows accepted for prediction (original index kept)
    issues: pd.DataFrame                  # row / column / level / message
    rejected: list = field(default_factory=list)
    n_rows: int = 0


@lru_cache(maxsize=1)
def _train_ranges():
    f = DATA_PROCESSED / "dev.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return {c: (float(d[c].min()), float(d[c].max())) for c in ["temp", "atemp", "humidity", "windspeed"]}


def validate(df: pd.DataFrame) -> Validation:
    """Validate raw input records. Never raises for bad *values* - they are reported as issues:
    * missing/renamed required columns -> InputError (whole file unusable)
    * unparseable datetime -> row rejected
    * non-numeric / impossible values -> set to missing (imputed by the saved pipeline) + warning
    * unknown category codes -> warning (season/workingday are re-derived from the date; weather is imputed)
    * values outside the training range -> 'extreme' warning (prediction may be unreliable)."""
    if df is None or len(df) == 0:
        raise InputError("The input contains no rows.")
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d.loc[:, ~pd.Index(d.columns).duplicated()]
    missing = [c for c in RAW_FEATURES if c not in d.columns]
    if missing:
        raise InputError(f"Missing required column(s): {', '.join(missing)}. Required columns: {', '.join(RAW_FEATURES)}.")
    issues = []

    def add(i, col, level, msg):
        issues.append({"row": i, "column": col, "level": level, "message": msg})

    ignored = [c for c in d.columns if c in LEAKY_COLUMNS + [TARGET]]
    if ignored:
        add(-1, ", ".join(ignored), "info", "Target/leakage columns are ignored and never used for prediction.")
    d = d[RAW_FEATURES].copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce", format="mixed")
    rejected = []
    for i in d.index[d["datetime"].isna()]:
        add(i, "datetime", "error", "Unparseable or missing datetime (expected e.g. 2012-06-15 17:00:00) - row rejected.")
        rejected.append(i)
    for c in NUMERIC_COLS:
        raw = d[c]
        num = pd.to_numeric(raw, errors="coerce")
        for i in d.index[num.isna() & raw.notna() & (raw.astype(str).str.strip() != "")]:
            add(i, c, "warning", f"Non-numeric value '{raw[i]}' treated as missing.")
        for i in d.index[num.isna() & ~(raw.notna() & (raw.astype(str).str.strip() != "")) & ~d.index.isin(rejected)]:
            add(i, c, "warning", "Missing value - will be imputed by the saved pipeline.")
        d[c] = num
    for c, (lo, hi) in HARD_RANGE.items():
        bad = d[c].notna() & ((d[c] < lo) | (d[c] > hi))
        for i in d.index[bad]:
            add(i, c, "warning", f"Impossible value {d.at[i, c]} (valid {lo}-{hi}) treated as missing.")
        d.loc[bad, c] = np.nan
    for i in d.index[d["windspeed"] == 0]:
        add(i, "windspeed", "info", "windspeed = 0 is a sensor floor in the training data and is treated as missing.")
    for c, codes in VALID_CODES.items():
        bad = d[c].notna() & ~d[c].isin(codes)
        for i in d.index[bad]:
            extra = " (derived from the date)" if c in ("season", "workingday") else " (imputed)"
            add(i, c, "warning", f"Unknown category {d.at[i, c]} - allowed {codes}{extra}.")
        d.loc[bad, c] = np.nan
    for c, (lo, hi) in _train_ranges().items():
        ext = d[c].notna() & ((d[c] < lo - 1e-9) | (d[c] > hi + 1e-9))
        for i in d.index[ext]:
            add(i, c, "warning", f"Extreme value {d.at[i, c]:.1f}: outside training range [{lo:.1f}, {hi:.1f}] - prediction may be unreliable.")
    out_t = d["datetime"].notna() & ((d["datetime"] < TRAIN_START) | (d["datetime"] > TRAIN_END))
    for i in d.index[out_t]:
        add(i, "datetime", "warning", "Date outside the 2011-2012 training period - the model extrapolates (demand level may differ).")
    iss = pd.DataFrame(issues, columns=["row", "column", "level", "message"])
    return Validation(data=d.drop(index=rejected), issues=iss, rejected=rejected, n_rows=len(d))


class BikeDemandService:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.registry = json.loads((model_dir / "registry.json").read_text())
        self._cache = {}
        self.cluster_names = {int(k): v for k, v in json.loads((RESULTS_DIR / "cluster_names.json").read_text()).items()}
        self.count_threshold = float(self.registry["high_demand_threshold_count"])

    # ------------------------------------------------------------------ models
    def available(self, task: str):
        pref = {"regression": "reg_", "classification": "cls_"}[task]
        return sorted(p.stem[len(pref):] for p in self.model_dir.glob(f"{pref}*.joblib"))

    def default_model(self, task):
        return self.registry[task]["selected"]

    def model(self, task, name=None):
        name = name or self.default_model(task)
        key = (task, name)
        if key not in self._cache:
            f = self.model_dir / f"{'reg_' if task == 'regression' else 'cls_'}{name}.joblib"
            if not f.exists():
                raise InputError(f"Unknown {task} model '{name}'. Available: {self.available(task)}")
            self._cache[key] = joblib.load(f)
        return self._cache[key]

    def cluster_model(self):
        if "cluster" not in self._cache:
            self._cache["cluster"] = joblib.load(self.model_dir / "cluster_KMeans.joblib")
        return self._cache["cluster"]

    # ------------------------------------------------------------- prediction
    def predict(self, df, reg_model=None, cls_model=None, threshold=0.5, with_cluster=True):
        """Returns (results_df, validation). results_df has one row per INPUT row (rejected rows have NaN predictions)."""
        v = validate(df)
        res = pd.DataFrame(index=range(len(df)))
        res.index = df.index
        res["status"] = "ok"
        res["notes"] = ""
        if len(v.issues):
            for i, g in v.issues[v.issues.row >= 0].groupby("row"):
                lvl = "rejected" if (g.level == "error").any() else "warning"
                res.loc[i, "status"] = lvl
                res.loc[i, "notes"] = " | ".join(f"{c}: {m}" for c, m in zip(g.column, g.message))
        cols = ["predicted_count", "high_demand_probability", "high_demand_label", "cluster", "cluster_profile"]
        for c in cols:
            res[c] = np.nan if c not in ("high_demand_label", "cluster_profile") else None
        if len(v.data):
            Xv = v.data
            pred = np.clip(self.model("regression", reg_model).predict(Xv), 0, None)
            proba = self.model("classification", cls_model).predict_proba(Xv)[:, 1]
            res.loc[Xv.index, "predicted_count"] = np.round(np.asarray(pred, dtype=float), 1)
            res.loc[Xv.index, "high_demand_probability"] = np.round(np.asarray(proba, dtype=float), 4)
            res.loc[Xv.index, "high_demand_label"] = np.where(proba >= threshold, "HIGH", "normal")
            if with_cluster:
                cl = self.cluster_model().predict(Xv)
                res.loc[Xv.index, "cluster"] = cl
                res.loc[Xv.index, "cluster_profile"] = [self.cluster_names.get(int(c), str(c)) for c in cl]
        return pd.concat([df.reset_index(drop=True).set_index(df.index), res], axis=1), v

    # --------------------------------------------------------------- results
    def comparison_tables(self):
        out = {}
        for k, f in {"reg_test": "reg_test_results.csv", "cls_test": "cls_test_results.csv", "reg_cv": "reg_cv_default_vs_tuned.csv", "cls_cv": "cls_cv_default_vs_tuned.csv"}.items():
            p = RESULTS_DIR / f
            if p.exists():
                out[k] = pd.read_csv(p)
        return out
