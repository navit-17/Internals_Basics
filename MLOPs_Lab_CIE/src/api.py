from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib

app = FastAPI()

model = joblib.load("models/best_model.pkl")

class InputData(BaseModel):
    animal_weight_kg: float = Field(..., ge=1, le=100)
    condition_severity: int = Field(..., ge=1, le=5)
    treatment_type_index: int = Field(..., ge=1, le=4)
    animal_age_years: float = Field(..., ge=0.5, le=15)

@app.get("/status")
def status():
    return {"alive": True, "service": "VetPulse recovery_days API"}

@app.post("/predict")
def predict(data: InputData):
    features = [[
        data.animal_weight_kg,
        data.condition_severity,
        data.treatment_type_index,
        data.animal_age_years
    ]]
    prediction = model.predict(features)[0]
    return {"prediction": float(prediction)}