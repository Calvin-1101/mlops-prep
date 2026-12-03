"""
Serve the model via FastAPI 
"""

import logging
import os
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_URI = os.getenv("MODEL_URI", "models:/california-housing@champion")
logger = logging.getLogger(__name__)
#Request/Response schemas 

REQUESTS = Counter(
    "api_requests_total", "HTTP requests", ["method", "path", "status"]
)
LATENCY = Histogram(
    "api_request_duration_seconds", "Request latency in seconds", ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PREDICTIONS = Histogram(
    "model_prediction_value", "Predicted median house value ($100k)",
    buckets=(0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5),
)
MODEL_LOADED = Gauge("model_loaded", "1 if the model is loaded, else 0")



class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of the block group, in $10k")
    HouseAge: float = Field(ge=0, le=100, description="Median house age, years")
    AveRooms: float = Field(gt=0, description="Average rooms per household")
    AveBedrms: float = Field(gt=0, description="Average bedrooms per household")
    Population: float = Field(ge=0, description="Block group population")
    AveOccup: float = Field(gt=0, description="Average household members")
    Latitude: float = Field(ge=32, le=42, description="California only")
    Longitude: float = Field(ge=-125, le=-114, description="California only")


class PredictRequest(BaseModel):
    features: list[HouseFeatures] = Field(min_length=1, max_length = 1000)


class PredictResponse(BaseModel):
    preds: list[float] 
    model_uri: str 


#model loading 
def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.pyfunc.load_model(MODEL_URI)


@asynccontextmanager
async def lifespan(app: FastAPI): 
    #runs once at startup -> loads the model a single time not on every request 
    try:
        app.state.model = load_model() 
        MODEL_LOADED.set(1)
    except Exception: 
        logger.exception("Failed to load model from %s", MODEL_URI)
        app.state.model = None 
        MODEL_LOADED.set(0)
    yield 

def model_loaded() -> bool:
    return getattr(app.state,'model',None) is not None 

app = FastAPI(title = "California Housing API", lifespan = lifespan)

#ADDING MIDDLEWARE THAT TIMES AND COUNTS EVERY REQUEST
@app.middleware("http")
async def record_metrics(request: Request, call_next): 
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = route.path if route else "unmatched" 
    if path != "/metrics":
        LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response

@app.get("/metrics", include_in_schema=False)
def metrics() -> Response: 
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)

#endpoints 
@app.get("/health")
def health() -> dict: 
    return {"status": "ok"}

@app.get("/ready")
def ready(): 
    if not model_loaded():
        raise HTTPException(status_code=503, detail ="model not loaded")

    return {"status": "ready", "model_uri": MODEL_URI}



@app.post("/predict", response_model = PredictResponse)
def predict(request:PredictRequest) -> PredictResponse:
    if not model_loaded():
        raise HTTPException(status_code=503, detail='model not loaded')
    df = pd.DataFrame([row.model_dump() for row in request.features])
    prediction = app.state.model.predict(df)
    for p in prediction:
        PREDICTIONS.observe(float(p))
    return PredictResponse(preds=[float(p) for p in prediction], model_uri=MODEL_URI)