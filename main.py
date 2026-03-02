from fastapi import FastAPI,Body
import joblib
import numpy as np

app = FastAPI()

# Load model
model = joblib.load("models/fraud_model.pkl")

THRESHOLD = 0.3


@app.get("/")
def home():
    return {"message": "Fraud Detection API is running!"}


@app.post("/predict")
def predict(transaction: list = Body(...)):
    data = np.array(transaction).reshape(1, -1)

    prob = model.predict_proba(data)[0][1]

    prediction = "Fraud" if prob >= THRESHOLD else "Normal"

    return {
        "fraud_probability": float(prob),
        "prediction": prediction,
        "threshold_used": THRESHOLD
    }