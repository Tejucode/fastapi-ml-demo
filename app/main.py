from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict, train_and_save_model

app = FastAPI(title="Real Dataset ML FastAPI Demo")

# Train model at startup
@app.on_event("startup")
def startup_event():
    train_and_save_model()

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def home():
    return {"message": "California House Dataset ML API is running"}

@app.post("/predict")
def predict_house_price(data: HouseFeatures):
    features = [
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]
    result = predict(features)
    return {"predicted_price": result}
