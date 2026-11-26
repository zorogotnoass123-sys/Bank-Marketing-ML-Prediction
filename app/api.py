
from pathlib import Path
import json

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal


# Locate the saved model and metadata
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "bank_marketing_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "metadata.json"

# Load the trained model once when the API starts
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)


app = FastAPI(
    title="Bank Marketing Prediction API",
    description="Predicts the probability that a customer will subscribe to a term deposit.",
    version=metadata["model_version"]
)


class CustomerData(BaseModel):
    age: int = Field(ge=18, le=100, description="Customer age")
    balance: int = Field(description="Average yearly account balance")

    job: Literal[
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ]

    marital: Literal["divorced", "married", "single"]

    education: Literal["primary", "secondary", "tertiary", "unknown"]

    default: Literal["yes", "no"]
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]


@app.get("/")
def home():
    return {
        "message": "Bank Marketing Prediction API is running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": metadata["model_name"],
        "model_version": metadata["model_version"]
    }


@app.post("/predict")
def predict(customer: CustomerData):

    # Convert the submitted customer information into a DataFrame
    import pandas as pd

    customer_df = pd.DataFrame([customer.model_dump()])

    # Get the probability of subscribing
    probability = float(model.predict_proba(customer_df)[0][1])

    # Use the documented 0.5 classification threshold
    threshold = metadata["decision_threshold"]

    prediction = "yes" if probability >= threshold else "no"

    return {
        "prediction": prediction,
        "subscription_probability": round(probability, 4),
        "decision_threshold": threshold,
        "recommendation": (
            "Priority review"
            if prediction == "yes"
            else "Normal queue"
        ),
        "model": metadata["model_name"],
        "model_version": metadata["model_version"]
    }
