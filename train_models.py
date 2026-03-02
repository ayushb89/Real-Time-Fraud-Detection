import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Load data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

print("Training models...\n")

# ===============================
# Logistic Regression
# ===============================
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

print("Logistic Regression:")
print(classification_report(y_test, lr_preds))
print("ROC-AUC:", roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]))
print("-"*50)

# ===============================
# Random Forest
# ===============================
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced")
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("Random Forest:")
print(classification_report(y_test, rf_preds))
print("ROC-AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]))
print("-"*50)

# ===============================
# XGBoost
# ===============================
xgb = XGBClassifier(scale_pos_weight=500)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

print("XGBoost:")
print(classification_report(y_test, xgb_preds))
print("ROC-AUC:", roc_auc_score(y_test, xgb.predict_proba(X_test)[:,1]))
print("-"*50)

# ===============================
# Isolation Forest
# ===============================
iso = IsolationForest(contamination=0.001)
iso.fit(X_train)

iso_preds = iso.predict(X_test)
iso_preds = [1 if x == -1 else 0 for x in iso_preds]

print("Isolation Forest:")
print(classification_report(y_test, iso_preds))