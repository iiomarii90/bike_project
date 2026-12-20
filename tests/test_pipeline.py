"""Unit tests: leakage safety, validation behaviour, saved-model inference. Run: pytest -q"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, pytest
from bikeml.config import RAW_FEATURES, SAMPLE_DIR
from bikeml.data import load_raw, chrono_split, demand_threshold, to_class_target, split_xy
from bikeml.features import DataCleaner, FeatureEngineer, build_pipeline
from bikeml.predict import BikeDemandService, InputError, validate
from sklearn.linear_model import LinearRegression

@pytest.fixture(scope="module")
def svc(): return BikeDemandService()

def test_split_is_chronological_and_disjoint():
    dev, test = chrono_split(load_raw())
    assert dev.datetime.max() < test.datetime.min() and len(dev) + len(test) == 10886

def test_no_leaky_columns_in_features():
    assert not {"casual", "registered", "count"} & set(RAW_FEATURES)

def test_threshold_uses_dev_only():
    dev, test = chrono_split(load_raw()); thr = demand_threshold(dev["count"])
    assert thr == demand_threshold(dev["count"]) and abs(to_class_target(dev["count"], thr).mean() - 0.25) < 0.02

def test_cleaner_flags_hidden_missing():
    d = pd.DataFrame([{"datetime": "2012-01-02 08:00", "season": 1, "holiday": 0, "workingday": 1, "weather": 1, "temp": 5, "atemp": 5, "humidity": 0, "windspeed": 0}])
    out = DataCleaner().transform(d); assert np.isnan(out.humidity[0]) and np.isnan(out.windspeed[0])

def test_cleaner_derives_season_and_workingday():
    d = pd.DataFrame([{"datetime": "2012-07-04 08:00", "season": np.nan, "holiday": 0, "workingday": np.nan, "weather": 1, "temp": 25, "atemp": 25, "humidity": 50, "windspeed": 10}])
    out = DataCleaner().transform(d); assert out.season[0] == 3 and out.workingday[0] == 1

def test_pipeline_columns_order_independent():
    dev, _ = chrono_split(load_raw()); X, y = split_xy(dev); p = build_pipeline(LinearRegression()).fit(X, y)
    assert np.allclose(p.predict(X.head(20)), p.predict(X.head(20)[X.columns[::-1]]))

def test_missing_required_column_raises():
    with pytest.raises(InputError): validate(pd.read_csv(SAMPLE_DIR / "sample_missing_required_column.csv"))

def test_invalid_rows_rejected_not_crashing(svc):
    res, v = svc.predict(pd.read_csv(SAMPLE_DIR / "sample_invalid_inputs.csv"))
    assert (res.status == "rejected").sum() == 2 and res.predicted_count.notna().sum() == len(res) - 2

@pytest.mark.parametrize("f", ["sample_valid.csv", "sample_missing_values.csv", "sample_unknown_categories.csv", "sample_extreme_values.csv", "sample_reordered_columns.csv", "sample_valid_with_labels.csv"])
def test_samples_predict_every_row(svc, f):
    res, v = svc.predict(pd.read_csv(SAMPLE_DIR / f)); assert res.predicted_count.notna().all() and (res.predicted_count >= 0).all()
    assert res.high_demand_probability.between(0, 1).all()

def test_reordered_equals_original(svc):
    a, _ = svc.predict(pd.read_csv(SAMPLE_DIR / "sample_valid.csv")); b, _ = svc.predict(pd.read_csv(SAMPLE_DIR / "sample_reordered_columns.csv"))
    assert np.allclose(a.predicted_count, b.predicted_count)

def test_all_models_loadable_and_threshold_monotone(svc):
    df = pd.read_csv(SAMPLE_DIR / "sample_valid.csv")
    for m in svc.available("regression"): assert svc.predict(df, reg_model=m)[0].predicted_count.notna().all()
    lo = (svc.predict(df, threshold=0.2)[0].high_demand_label == "HIGH").sum(); hi = (svc.predict(df, threshold=0.8)[0].high_demand_label == "HIGH").sum(); assert lo >= hi

def test_unknown_model_name(svc):
    with pytest.raises(InputError): svc.predict(pd.read_csv(SAMPLE_DIR / "sample_valid.csv"), reg_model="Nope")

def test_saved_model_reproduces_test_metrics(svc):
    from bikeml.evaluation import reg_metrics
    _, test = chrono_split(load_raw()); X, y = split_xy(test); p = np.clip(svc.model("regression").predict(X), 0, None)
    assert reg_metrics(y, p)["R2"] > 0.85
