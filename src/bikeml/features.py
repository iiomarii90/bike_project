"""Reusable preprocessing components: cleaning, feature engineering, ColumnTransformer builder.

Everything is a scikit-learn transformer, so a single fitted Pipeline can be saved with joblib and
re-used unchanged at inference time (learned statistics come from training data only)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_regression
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from .config import RAW_FEATURES, SEED

NUMERIC_RAW = ["temp", "atemp", "humidity", "windspeed"]


class MissingColumnsError(ValueError):
    pass


class DataCleaner(BaseEstimator, TransformerMixin):
    """Stateless cleaning of raw records.

    * enforces column order / types (so reordered CSV columns are harmless)
    * physically impossible values -> NaN (humidity <= 0 or > 100, temp outside [-30, 55], ...)
    * windspeed == 0 is a sensor floor / missing code (smallest real reading is 6.0032) -> NaN
    * unknown category codes -> NaN ; season / workingday are re-derived from the date when missing
    """

    def __init__(self, zero_as_missing=True):
        self.zero_as_missing = zero_as_missing

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X.columns = [str(c).strip().lower() for c in X.columns]
        miss = [c for c in RAW_FEATURES if c not in X.columns]
        if miss:
            raise MissingColumnsError(f"Missing required columns: {miss}")
        X = X[RAW_FEATURES]
        X["datetime"] = pd.to_datetime(X["datetime"], errors="coerce", format="mixed")
        for c in RAW_FEATURES[1:]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X.loc[(X["humidity"] <= 0) | (X["humidity"] > 100), "humidity"] = np.nan
        X.loc[X["windspeed"] < 0, "windspeed"] = np.nan
        if self.zero_as_missing:
            X.loc[X["windspeed"] == 0, "windspeed"] = np.nan
        for c in ("temp", "atemp"):
            X.loc[(X[c] < -30) | (X[c] > 55), c] = np.nan
        X.loc[~X["season"].isin([1, 2, 3, 4]), "season"] = np.nan
        X.loc[~X["weather"].isin([1, 2, 3, 4]), "weather"] = np.nan
        for c in ("holiday", "workingday"):
            X.loc[~X[c].isin([0, 1]), c] = np.nan
        month = X["datetime"].dt.month
        X["season"] = X["season"].fillna(((month - 1) // 3 + 1).astype(float))
        X["holiday"] = X["holiday"].fillna(0)
        derived_wd = ((X["datetime"].dt.dayofweek < 5) & (X["holiday"] == 0)).astype(float)
        derived_wd[X["datetime"].isna()] = np.nan
        X["workingday"] = X["workingday"].fillna(derived_wd)
        return X.reset_index(drop=True)


def feature_groups(feature_set: str):
    """Return (numeric, categorical, binary) column names produced by FeatureEngineer."""
    num, cat, binary = ["temp", "atemp", "humidity", "windspeed"], ["season", "weather"], ["holiday", "workingday"]
    if feature_set in ("basic_dt", "engineered"):
        cat = cat + ["hour", "month", "dayofweek"]
        binary = binary + ["year_2012"]
    if feature_set == "engineered":
        num = num + ["temp_diff", "temp_hum", "hour_sin", "hour_cos", "month_sin", "month_cos"]
        binary = binary + ["is_weekend", "rush_hour", "windspeed_missing"]
    return num, cat, binary


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive calendar and interaction features from the datetime + weather columns.

    feature_set: 'original' (8 raw columns), 'basic_dt' (+hour/month/dow/year) or 'engineered' (all)."""

    def __init__(self, feature_set="engineered"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        dt = X["datetime"]
        out = X[["temp", "atemp", "humidity", "windspeed", "season", "weather", "holiday", "workingday"]].copy()
        hour, month, dow = dt.dt.hour.astype(float), dt.dt.month.astype(float), dt.dt.dayofweek.astype(float)
        if self.feature_set in ("basic_dt", "engineered"):
            out["hour"], out["month"], out["dayofweek"] = hour, month, dow
            out["year_2012"] = (dt.dt.year == 2012).astype(float)
        if self.feature_set == "engineered":
            out["temp_diff"] = X["atemp"] - X["temp"]                    # perceived minus real temperature
            out["temp_hum"] = X["temp"] * X["humidity"] / 100.0          # muggy-ness interaction
            out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
            out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)
            out["is_weekend"] = (dow >= 5).astype(float)
            out["rush_hour"] = ((X["workingday"] == 1) & hour.isin([7, 8, 9, 16, 17, 18, 19])).astype(float)
            out["windspeed_missing"] = X["windspeed"].isna().astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        n, c, b = feature_groups(self.feature_set)
        return np.array(n + c + b)


def _make_imputer(kind):
    return {"median": lambda: SimpleImputer(strategy="median"),
            "mean": lambda: SimpleImputer(strategy="mean"),
            "knn": lambda: KNNImputer(n_neighbors=5),
            "iterative": lambda: IterativeImputer(max_iter=10, random_state=SEED),
            "none": lambda: "passthrough"}[kind]()


def _make_scaler(kind):
    return {"standard": StandardScaler, "minmax": MinMaxScaler}.get(kind, lambda: "passthrough")()


def build_preprocessor(feature_set="engineered", scaler="standard", imputer="median", sparse=False):
    """ColumnTransformer: numeric -> impute + scale, categorical -> impute + one-hot, binary -> impute."""
    num, cat, binary = feature_groups(feature_set)
    num_pipe = Pipeline([("imputer", _make_imputer(imputer)), ("scaler", _make_scaler(scaler))])
    cat_imp = SimpleImputer(strategy="most_frequent") if imputer != "none" else "passthrough"
    cat_pipe = Pipeline([("imputer", cat_imp),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse))])
    bin_pipe = SimpleImputer(strategy="most_frequent") if imputer != "none" else "passthrough"
    return ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat), ("bin", bin_pipe, binary)],
                             verbose_feature_names_out=False).set_output(transform="default")


def build_pipeline(model, feature_set="engineered", scaler="standard", imputer="median",
                   zero_as_missing=True, pca=None, select_k=None):
    """Full leakage-safe pipeline: clean -> engineer -> preprocess [-> PCA | SelectKBest] -> model."""
    steps = [("clean", DataCleaner(zero_as_missing=zero_as_missing)),
             ("fe", FeatureEngineer(feature_set)),
             ("prep", build_preprocessor(feature_set, scaler, imputer))]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    if select_k is not None:
        steps.append(("select", SelectKBest(mutual_info_regression, k=select_k)))
    steps.append(("model", model))
    return Pipeline(steps)


# ----------------------------------------------------------------------------------- clustering
CLUSTER_FEATURES = ["hour_sin", "hour_cos", "month_sin", "month_cos", "temp", "humidity",
                    "windspeed", "workingday", "weather"]


def build_cluster_preprocessor(scaler="standard"):
    """Clustering input = time + weather context ONLY (no count / casual / registered)."""
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", _make_scaler(scaler))])
    return ColumnTransformer([("c", pipe, CLUSTER_FEATURES)], verbose_feature_names_out=False)


def build_cluster_pipeline(model, scaler="standard", zero_as_missing=True):
    return Pipeline([("clean", DataCleaner(zero_as_missing)), ("fe", FeatureEngineer("engineered")),
                     ("prep", build_cluster_preprocessor(scaler)), ("model", model)])


def transform_for_clustering(df, scaler="standard"):
    """Fit the (unsupervised) preprocessing part and return the matrix + the fitted transformers."""
    front = Pipeline([("clean", DataCleaner()), ("fe", FeatureEngineer("engineered")),
                      ("prep", build_cluster_preprocessor(scaler))])
    Z = front.fit_transform(df)
    return Z, front
