from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from model_pipeline import load_model, predict

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
SCALER_PATH = PROJECT_DIR / "scaler.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(MODEL_PATH)
    app.state.scaler = joblib.load(SCALER_PATH)
    yield


app = FastAPI(title="API de prédiction du churn", lifespan=lifespan)


class ClientFeatures(BaseModel):
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float


@app.post("/predict")
def predict_client(client: ClientFeatures, request: Request):
    features = pd.DataFrame([client.model_dump()])

    try:
        result = predict(
            features,
            model=request.app.state.model,
            scaler=request.app.state.scaler,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"prediction": int(result[0])}
