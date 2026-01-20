from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict, train_and_save_model

app = FastAPI(title="California Housing Dataset ML FastAPI Demo")


prediction_store = []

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

# POST → Predict + store result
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

    record = {
        "input": data.dict(),
        "predicted_price": result
    }

    prediction_store.append(record)

    return record

# GET → View prediction history
@app.get("/predictions")
def get_predictions():
    return {
        "count": len(prediction_store),
        "data": prediction_store
    }

# DELETE → Clear prediction history
@app.delete("/predictions")
def delete_predictions():
    prediction_store.clear()
    return {"message": "All stored predictions deleted successfully"}
