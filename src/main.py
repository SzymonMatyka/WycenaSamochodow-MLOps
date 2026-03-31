from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd

app = FastAPI(title="Wycena Samochodów API", description="API do przewidywania cen aut używanych")

class CarFeatures(BaseModel):
    Brand: str
    Model: str
    Year: int
    KM_Driven: int
    Fuel: str
    Seller_Type: str
    Transmission: str
    Owner: str


model = mlflow.sklearn.load_model("best_model")


@app.post("/predict")
def predict_price(car: CarFeatures):
    data_dict = car.model_dump()
    data_df = pd.DataFrame([data_dict])

    prediction = model.predict(data_df)

    return {"predicted_price": float(prediction[0])}