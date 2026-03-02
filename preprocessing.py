import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
print("🚀 Script started")

# Get base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "creditcard.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def load_data():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    return df


def clean_data(df):
    print("Cleaning data...")
    df = df.dropna()
    return df


def scale_features(df):
    print("Scaling features...")
    scaler = StandardScaler()

    df["Amount"] = scaler.fit_transform(df[["Amount"]])
    df["Time"] = scaler.fit_transform(df[["Time"]])

    return df


def split_data(df):
    print("Splitting data...")
    X = df.drop("Class", axis=1)
    y = df["Class"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def save_data(X_train, X_test, y_train, y_test):
    print("Saving processed data...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    X_train.to_csv(os.path.join(PROCESSED_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DIR, "y_test.csv"), index=False)


def run_pipeline():
    df = load_data()
    df = clean_data(df)
    df = scale_features(df)

    X_train, X_test, y_train, y_test = split_data(df)
    save_data(X_train, X_test, y_train, y_test)

    print("✅ Preprocessing completed successfully!")


if __name__ == "__main__":
    run_pipeline()