from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os
import numpy as np

app = FastAPI(
    title="Otomoto Car Price Predictor",
    description="Wycena samochodów w Polsce oparta na modelu Machine Learning (XGBoost)",
    version="1.0.0"
)

MODEL_PATH = "best_model/model.pkl"

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = None
        print("Brak modelu")
except Exception as e:
    model = None
    print(f"Błąd: {e}")


class CarFeatures(BaseModel):
    Brand: str = Field(..., example="Volkswagen", description="Marka samochodu")
    Model: str = Field(..., example="Golf", description="Model samochodu (tylko pierwsze słowo, np. Golf, Passat)")
    Year: int = Field(..., example=2018, ge=1950, le=2025, description="Rok produkcji")
    KM_Driven: int = Field(..., example=150000, ge=0, description="Przebieg w kilometrach")
    Fuel: str = Field(..., example="Benzyna", description="Rodzaj paliwa (Benzyna, Diesel, LPG, Hybryda, Elektryczny)")
    Transmission: str = Field(..., example="Manualna", description="Skrzynia biegów (Manualna, Automatyczna)")


class PredictionResponse(BaseModel):
    predicted_price_pln: float


@app.get("/")
def read_root():
    return {"message": "Działa, przejdź pod /docs"}


@app.post("/predict", response_model=PredictionResponse)
def predict_price(car: CarFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model nie jest dostępny na serwerze.")

    try:
        input_data = pd.DataFrame([car.dict()])

        prediction_log = model.predict(input_data)

        predicted_price = round(float(np.expm1(prediction_log[0])), 2)

        return {"predicted_price_pln": predicted_price}

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Błąd przetwarzania danych przez model: {str(e)}")