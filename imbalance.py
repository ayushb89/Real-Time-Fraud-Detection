import pandas as pd

# Load processed labels
y_train = pd.read_csv("data/processed/y_train.csv")

# Count fraud vs normal
counts = y_train["Class"].value_counts()

print("\n📊 Class Distribution:")
print(counts)

fraud_ratio = counts[1] / len(y_train)

print("\n⚠️ Fraud Percentage:")
print(f"{fraud_ratio * 100:.4f}%")