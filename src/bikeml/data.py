"""Data loading, chronological splitting and target definition."""
import numpy as np
import pandas as pd

from .config import (DATA_RAW, TEST_FRACTION, HIGH_DEMAND_QUANTILE, RAW_FEATURES, TARGET)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Load the raw Kaggle 'Bike Sharing Demand' training file (10,886 hourly records)."""
    df = pd.read_csv(path, parse_dates=["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def chrono_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Time-aware split. The last `test_fraction` of the timeline (cut on a day boundary) is the
    independent test set; everything before it is the development set (CV / tuning / selection)."""
    days = df["datetime"].dt.normalize()
    unique_days = np.sort(days.unique())
    cut_day = unique_days[int(len(unique_days) * (1 - test_fraction))]
    dev = df[days < cut_day].reset_index(drop=True)
    test = df[days >= cut_day].reset_index(drop=True)
    return dev, test


def make_groups(df: pd.DataFrame) -> np.ndarray:
    """Group id = calendar day -> all 24 hours of one day always stay in the same fold."""
    return pd.factorize(df["datetime"].dt.date)[0]


def demand_threshold(y_dev, q: float = HIGH_DEMAND_QUANTILE) -> float:
    """High-demand cut-off learned on the development set ONLY (no test information)."""
    return float(np.quantile(np.asarray(y_dev), q))


def to_class_target(y, threshold: float) -> np.ndarray:
    return (np.asarray(y) >= threshold).astype(int)


def split_xy(df: pd.DataFrame):
    return df[RAW_FEATURES].copy(), df[TARGET].astype(float).copy()
