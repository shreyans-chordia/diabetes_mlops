import json
import logging
import os
import time
from contextlib import asynccontextmanager

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = "model"
SERVING_CONFIG = os.path.join(MODEL_DIR, "serving_config.json")
DEFAULT_THRESHOLD = 0.5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("diabetes_api")


class PatientData(BaseModel):
    """Inputs with plausible ranges. 0 is allowed where the dataset uses it for 'not measured'."""

    model_config = ConfigDict(extra="forbid")

    Pregnancies: float = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=300, description="Plasma glucose (mg/dL)")
    BloodPressure: float = Field(ge=0, le=200, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(ge=0, le=100, description="Triceps skin fold (mm)")
    Insulin: float = Field(ge=0, le=1000, description="2-hour serum insulin (mu U/ml)")
    BMI: float = Field(ge=0, le=80)
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: float = Field(ge=1, le=120)


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    threshold: float
    status: str


def load_serving_config(path=SERVING_CONFIG):
    """Settings written by training next to the model. Falls back to a 0.5 threshold."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"threshold": DEFAULT_THRESHOLD}


def estimator_name(model):
    """Class name of the final estimator (looks inside a Pipeline)."""
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    return type(final).__name__


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not at import time
    app.state.model = mlflow.sklearn.load_model(MODEL_DIR)
    app.state.serving_config = load_serving_config()
    app.state.threshold = float(app.state.serving_config.get("threshold", DEFAULT_THRESHOLD))
    logger.info(
        "Loaded %s from ./%s (decision threshold %.2f, registered version %s)",
        estimator_name(app.state.model),
        MODEL_DIR,
        app.state.threshold,
        app.state.serving_config.get("registered_version", "unknown"),
    )
    yield
    logger.info("Shutting down")


app = FastAPI(title="Diabetes Prediction API", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_source": MODEL_DIR}


@app.get("/model-info")
def model_info(request: Request):
    state = request.app.state
    return {
        "estimator": estimator_name(state.model),
        "threshold": state.threshold,
        "model_source": MODEL_DIR,
        **{k: v for k, v in state.serving_config.items() if k != "threshold"},
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData, request: Request):
    state = request.app.state
    start = time.perf_counter()

    input_data = pd.DataFrame([patient.model_dump()])
    probability = float(state.model.predict_proba(input_data)[0][1])
    prediction = int(probability >= state.threshold)

    # Log the outcome only, never the patient's measurements
    logger.info(
        "prediction=%d probability=%.3f threshold=%.2f latency_ms=%.1f",
        prediction,
        probability,
        state.threshold,
        (time.perf_counter() - start) * 1000,
    )

    return PredictionResponse(
        prediction=prediction,
        probability=probability,
        threshold=state.threshold,
        status="diabetic" if prediction == 1 else "healthy",
    )
