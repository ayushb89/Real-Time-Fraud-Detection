import requests
import random
import time

API_URL = "http://127.0.0.1:8000/predict"

print("Starting real-time transaction simulation...\n")

while True:
    if random.random() < 0.3:
        print("🚨 FORCED FRAUD TRANSACTION")

        transaction = [0]*30
        transaction[0] = -5
        transaction[3] = 4
        transaction[13] = -10

    else:
        transaction = [random.uniform(-2, 2) for _ in range(30)]

    response = requests.post(API_URL, json=transaction)
    result = response.json()

    print("Fraud Probability:", result["fraud_probability"])
    print("Prediction:", result["prediction"])
    print("-" * 40)

    time.sleep(2)