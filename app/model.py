import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])


model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.joblib")

def predict(value: float):
    model = joblib.load("model.joblib")
    prediction = model.predict(np.array([[value]]))
    return prediction[0]
    