import pandas as pd
from imblearn.over_sampling import SMOTE

# Load processed training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv")

print("Before SMOTE:")
print(y_train["Class"].value_counts())

# Apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_resampled["Class"]).value_counts())