import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

# Load data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

# Train XGBoost
model = XGBClassifier(scale_pos_weight=500, use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# Get probabilities
probs = model.predict_proba(X_test)[:,1]

print("\nThreshold | Precision | Recall | F1")
print("----------------------------------------")

for threshold in np.arange(0.1, 0.91, 0.1):
    preds = (probs >= threshold).astype(int)
    
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    
    print(f"{threshold:.1f}       | {precision:.3f}     | {recall:.3f}  | {f1:.3f}")