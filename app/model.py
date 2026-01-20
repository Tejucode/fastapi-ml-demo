# Author: Tejaswini

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

MODEL_PATH = "model.joblib"

def train_and_save_model():
    # Load real dataset
    data = fetch_california_housing()
    X = data.data
    y = data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)

def load_model():
    return joblib.load(MODEL_PATH)

def predict(features: list):
    model = load_model()
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    return float(prediction[0])
