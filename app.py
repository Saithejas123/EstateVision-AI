"""Local-first API. Only load artifacts trained locally; joblib is not a safe format for untrusted files."""
from pathlib import Path
from functools import lru_cache
import os
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import joblib
from pydantic import BaseModel, Field
from schema import FIELDS, INTEGERS
from valuation import predict

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("ESTATE_MODEL_PATH", str(BASE/"artifacts"/"models.joblib")))
app = FastAPI(title="EstateVision AI", version="1.0.0", description="Research API. Not a certified property appraisal.")
app.mount("/static", StaticFiles(directory=BASE/"static"), name="static")

@lru_cache(maxsize=1)
def get_bundle():
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Model not trained. Run python train.py first.")
    return joblib.load(MODEL_PATH)

def estimate(value):
    try:
        result = predict(value, get_bundle())
        result["dataset_kind"] = get_bundle()["report"]["dataset_kind"]
        result["disclaimer"] = "Educational research estimate; not a market price or appraisal."
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

class BatchRequest(BaseModel):
    properties: list[dict[str, Any]] = Field(min_length=1, max_length=50)

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE/"static"/"index.html")

@app.get("/api/health")
def health():
    return {"status": "ready" if MODEL_PATH.is_file() else "training_required"}

@app.get("/api/schema")
def schema():
    return [{"name": k, "label": label, "min": lo if isinstance(lo,(int,float)) else None,
             "max": hi, "options": lo if isinstance(lo,list) else None,
             "sample": sample, "integer": k in INTEGERS} for k,label,lo,hi,sample in FIELDS if k!="ratio"]

@app.post("/api/predict")
def predict_one(values: dict[str,Any]):
    return estimate(values)

@app.post("/api/batch")
def batch(req: BatchRequest):
    results=[]
    for i, row in enumerate(req.properties):
        try:
            results.append({"index": i, "result": estimate(row)})
        except HTTPException as exc:
            if exc.status_code == 503: raise
            results.append({"index": i, "error": exc.detail})
    return {"results":results}

@app.get("/api/metrics")
def metrics():
    bundle=get_bundle()
    return {**bundle["report"], "feature_importance":bundle["analysis"]["importance"],
            "actual":bundle["analysis"]["actual"],"predicted":bundle["analysis"]["predicted"]}

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1",port=8000)
