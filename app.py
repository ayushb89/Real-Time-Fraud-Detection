import streamlit as st
import requests

st.title("💳 Real-Time Fraud Detection System")

st.write("Enter 30 transaction features to check fraud probability.")

features = []

cols = st.columns(5)

for i in range(30):
    with cols[i % 5]:
        val = st.number_input(f"Feature {i+1}", value=0.0)
        features.append(val)

if st.button("🔍 Predict Fraud"):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=features
        )

        result = response.json()

        prob = result["fraud_probability"]
        prediction = result["prediction"]

        st.subheader("📊 Prediction Result")

        st.metric("Fraud Probability", f"{prob:.6f}")

        if prediction == "Fraud":
            st.error("🚨 FRAUD DETECTED!")
        else:
            st.success("✅ Transaction is Normal")

    except:
        st.error("⚠️ Cannot connect to API. Make sure FastAPI server is running.")