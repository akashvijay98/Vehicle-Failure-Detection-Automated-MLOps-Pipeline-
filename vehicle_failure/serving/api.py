"""Run vehicle_failure.serving.api:app as the gateway and vehicle_failure.serving.api:container inside SageMaker."""
from contextlib import asynccontextmanager
from functools import lru_cache
import json
import os
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from vehicle_failure.model_files import read_model

COLUMNS = json.loads(Path(__file__).with_name("feature_names.json").read_text())


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: dict[str, FiniteFloat | None]

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):
        if set(values) != set(COLUMNS):
            raise ValueError("Supply exactly the keys from /features. Use null for missing values.")
        observed = [v for v in values.values() if v is not None]
        if not observed or max(map(abs, observed)) > float(np.finfo("float32").max):
            raise ValueError("Expected at least one measurement and values within float32 range")
        return values


class Prediction(BaseModel):
    label: int = Field(ge=0, le=1)
    score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)


@lru_cache
def predictor(folder):
    model, meta = read_model(Path(folder))
    if meta["features"] != COLUMNS or model.get_booster().feature_names != COLUMNS:
        raise RuntimeError("Model schema mismatch")
    return model, meta["selected"]["threshold"]


def classify(record, folder):
    model, threshold = predictor(folder)
    frame = pd.DataFrame([record.features], columns=COLUMNS, dtype="float32")
    score = float(model.predict_proba(frame)[0, 1])
    return Prediction(label=int(score >= threshold), score=score, threshold=threshold)


@asynccontextmanager
async def startup(app):
    predictor("/opt/ml/model")
    yield


container = FastAPI(lifespan=startup)
app = FastAPI(title="Scania APS fault classification")


@container.get("/ping")
def ping():
    return {"status": "ready"}


@container.post("/invocations")
def invoke(record: Record) -> Prediction:
    return classify(record, "/opt/ml/model")


@app.get("/features")
def features():
    return COLUMNS


@lru_cache
def runtime():
    return boto3.client("sagemaker-runtime")


@app.post("/predict")
def predict(record: Record) -> Prediction:
    if folder := os.getenv("LOCAL_MODEL_DIR"):
        return classify(record, folder)
    if not (endpoint := os.getenv("ENDPOINT_NAME")):
        raise HTTPException(503, "No inference backend configured")
    try:
        response = runtime().invoke_endpoint(
            EndpointName=endpoint, ContentType="application/json",
            Accept="application/json", Body=record.model_dump_json().encode())
        return Prediction.model_validate_json(response["Body"].read())
    except (BotoCoreError, ClientError, ValueError) as exc:
        raise HTTPException(502, "SageMaker inference failed") from exc
