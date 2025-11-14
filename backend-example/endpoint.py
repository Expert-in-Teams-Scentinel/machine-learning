# example FastAPI endpoint
from fastapi import FastAPI
from pydantic import BaseModel
from backend_model import predict_from_metrics

app = FastAPI()

class MetricsPayload(BaseModel):
    metrics: dict

@app.post("/predict")
def predict(payload: MetricsPayload):
    result = predict_from_metrics(payload.metrics)
    return result
