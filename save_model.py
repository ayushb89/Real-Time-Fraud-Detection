import pandas as pd
import joblib
from xgboost import XGBClassifier

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()

print("Training final XGBoost model...")

# Train best model
model = XGBClassifier(scale_pos_weight=500)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/fraud_model.pkl")

print("✅ Model saved successfully!")