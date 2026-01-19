from fastapi import FastAPI
from app.model import predict

app = FastAPI(title="ML Prediction API")

@app.get("/")
def home():
    return {"message": "fastapi-ml-demo is up and running"}

@app.get("/predict")
def predict_value(x: float):
    prediction = predict(x)
    return {"input": x, "prediction": prediction}
