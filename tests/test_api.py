"""REST-API tests (bonus): successful requests and error handling."""
import io, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from fastapi.testclient import TestClient
from bikeml.api import app
from bikeml.config import SAMPLE_DIR
c = TestClient(app)

def test_health(): assert c.get("/health").json() == {"status": "ok"}
def test_models(): j = c.get("/models").json(); assert "XGBoost" in j["regression"] and j["selected"]["regression"]
def test_predict_ok():
    r = c.post("/predict", json={"records": [{"datetime": "2012-06-15 17:00:00", "season": 2, "workingday": 1, "weather": 1, "temp": 28, "atemp": 31, "humidity": 45, "windspeed": 11}], "threshold": 0.4})
    assert r.status_code == 200 and r.json()["predictions"][0]["predicted_count"] > 100
def test_predict_bad_datetime_reported():
    r = c.post("/predict", json={"records": [{"datetime": "xx", "temp": 10}]}); assert r.status_code == 200 and r.json()["n_rejected"] == 1
def test_predict_empty_422(): assert c.post("/predict", json={"records": []}).status_code == 422
def test_unknown_model_422(): assert c.post("/predict", json={"records": [{"datetime": "2012-06-15 17:00:00", "temp": 20}], "regression_model": "Nope"}).status_code == 422
def test_threshold_validation_422(): assert c.post("/predict", json={"records": [{"datetime": "2012-06-15 17:00:00"}], "threshold": 5}).status_code == 422
def test_batch_csv_ok():
    r = c.post("/predict/batch", files={"file": ("a.csv", (SAMPLE_DIR / "sample_valid.csv").read_bytes(), "text/csv")}); assert r.status_code == 200 and r.json()["n_rows"] == 40
def test_batch_wrong_type_415(): assert c.post("/predict/batch", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 415
def test_batch_missing_column_422():
    r = c.post("/predict/batch", files={"file": ("a.csv", (SAMPLE_DIR / "sample_missing_required_column.csv").read_bytes(), "text/csv")}); assert r.status_code == 422 and "windspeed" in r.json()["detail"]
