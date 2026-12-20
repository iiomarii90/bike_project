"""REST API (bonus): FastAPI service exposing the saved models.
Run:  uvicorn bikeml.api:app --reload --app-dir src      Docs: http://127.0.0.1:8000/docs"""
import io
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .predict import BikeDemandService, InputError

app = FastAPI(title="Bike Sharing Demand API", version="1.0.0",
              description="Hourly demand regression, high-demand classification and context clustering.")
_svc: Optional[BikeDemandService] = None


def svc() -> BikeDemandService:
    global _svc
    if _svc is None:
        _svc = BikeDemandService()
    return _svc


class Record(BaseModel):
    datetime: str = Field(..., examples=["2012-06-15 17:00:00"])
    season: Optional[float] = None
    holiday: Optional[float] = 0
    workingday: Optional[float] = None
    weather: Optional[float] = 1
    temp: Optional[float] = None
    atemp: Optional[float] = None
    humidity: Optional[float] = None
    windspeed: Optional[float] = None


class PredictRequest(BaseModel):
    records: List[Record]
    regression_model: Optional[str] = None
    classification_model: Optional[str] = None
    threshold: float = Field(0.5, ge=0.01, le=0.99)


def _run(df, reg, cls, thr):
    try:
        res, v = svc().predict(df, reg, cls, thr)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"n_rows": int(len(df)), "n_rejected": len(v.rejected),
            "issues": v.issues.to_dict("records"), "predictions": res.astype(object).where(res.notna(), None).to_dict("records")}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    s = svc()
    return {"regression": s.available("regression"), "classification": s.available("classification"),
            "selected": {"regression": s.default_model("regression"), "classification": s.default_model("classification")},
            "high_demand_count_threshold": s.count_threshold}


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.records:
        raise HTTPException(status_code=422, detail="'records' must contain at least one record.")
    df = pd.DataFrame([r.model_dump() for r in req.records])
    return _run(df, req.regression_model, req.classification_model, req.threshold)


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...), threshold: float = 0.5):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Please upload a .csv file.")
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read the CSV: {e}")
    return _run(df, None, None, threshold)
