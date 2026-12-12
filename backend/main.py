from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

# Load trained ML model
MODEL_PATH = Path(__file__).parent.parent / "models" / "best_model.pkl"
model = joblib.load(MODEL_PATH)

# Initialize FastAPI
app = FastAPI(
    title="E-commerce Purchase Prediction API",
    description="API for predicting customer purchase intention",
    version="1.0.0"
)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "E-commerce Purchase Prediction API is running!"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Customer input validation
class CustomerData(BaseModel):
    Administrative: float
    Administrative_Duration: float
    Informational: float
    Informational_Duration: float
    ProductRelated: float
    ProductRelated_Duration: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool


# Prediction endpoint
@app.post("/predict")
def predict(data: CustomerData):

    try:
        # Convert input into DataFrame
        customer_df = pd.DataFrame([data.model_dump()])

        # Generate prediction
        prediction = int(model.predict(customer_df)[0])

        # Calculate purchase probability
        probability = float(
            model.predict_proba(customer_df)[0][1]
        )

        # Convert prediction into readable result
        result = "Purchase" if prediction == 1 else "No Purchase"

        return {
            "prediction": result,
            "purchase_probability": round(probability * 100, 2),
            "message": "Prediction generated successfully"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )