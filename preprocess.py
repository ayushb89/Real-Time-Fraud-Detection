"""
Data Preprocessing Pipeline
WHY: Raw data is never model-ready. We need to handle missing values,
scale features, and split data in a way that prevents data leakage.
Industry standard is to fit transformers ONLY on training data.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDataPreprocessor:
    """
    End-to-end preprocessing pipeline for credit card fraud detection.
    
    WHY A CLASS: Encapsulating the scaler inside the class ensures we 
    always use the SAME scaler fitted on training data for inference.
    This prevents train-test leakage and ensures consistent production behavior.
    """

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.feature_columns = None

    def load_data(self) -> pd.DataFrame:
        """Load and perform initial validation."""
        logger.info(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        logger.info(f"Dataset shape: {df.shape}")
        logger.info(f"Fraud rate: {df['Class'].mean():.4%}")
        logger.info(f"Missing values: {df.isnull().sum().sum()}")
        
        return df

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        WHY: Raw features from PCA (V1-V28) are already transformed.
        We engineer additional features from 'Amount' and 'Time' 
        because the model can learn richer patterns from derived features.
        """
        df = df.copy()

        # Time-based features
        # WHY: Fraud patterns differ by time of day / hour
        df['Hour'] = (df['Time'] / 3600) % 24
        df['Is_Night'] = ((df['Hour'] >= 22) | (df['Hour'] <= 6)).astype(int)

        # Amount-based features
        # WHY: Log transform reduces skewness. Fraud often involves unusual amounts.
        df['Log_Amount'] = np.log1p(df['Amount'])
        df['Amount_Squared'] = df['Amount'] ** 2

        # Amount bins
        # WHY: Captures non-linear relationships between amount and fraud risk
        df['Amount_Bin'] = pd.cut(
            df['Amount'],
            bins=[0, 10, 50, 200, 1000, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(int)

        # Interaction features between top PCA components
        # WHY: V1, V4, V14 are commonly the most fraud-predictive PCA components
        df['V1_V4'] = df['V1'] * df['V4']
        df['V14_V17'] = df['V14'] * df['V17']

        # Drop raw Time and Amount (replaced by engineered versions)
        df.drop(['Time', 'Amount'], axis=1, inplace=True)

        logger.info(f"Feature engineering complete. Shape: {df.shape}")
        return df

    def split_data(self, df: pd.DataFrame, test_size: float = 0.2):
        """
        WHY STRATIFY: Fraud is rare (~0.17%). Without stratify=True,
        test set might have very few or no fraud cases by chance.
        Stratify ensures both sets have the same fraud ratio.
        """
        X = df.drop('Class', axis=1)
        y = df['Class']
        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=42,
            stratify=y  # CRITICAL for imbalanced datasets
        )

        logger.info(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
        logger.info(f"Train fraud rate: {y_train.mean():.4%}")
        logger.info(f"Test fraud rate: {y_test.mean():.4%}")

        return X_train, X_test, y_train, y_test

    def scale_features(self, X_train, X_test):
        """
        WHY FIT ONLY ON TRAIN: If we fit the scaler on all data,
        test set information leaks into training — this inflates metrics.
        Industry rule: fit on train, transform both train and test.
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)  # Only transform, never fit

        return (
            pd.DataFrame(X_train_scaled, columns=self.feature_columns),
            pd.DataFrame(X_test_scaled, columns=self.feature_columns)
        )

    def handle_imbalance(self, X_train, y_train, strategy: str = "smote"):
        """
        WHY HANDLE IMBALANCE:
        With 0.17% fraud rate, a model that predicts everything as
        legitimate gets 99.83% accuracy — but catches ZERO fraud.
        We need techniques to force the model to learn fraud patterns.

        Strategies:
        - SMOTE: Generates synthetic minority (fraud) samples
        - SMOTETomek: SMOTE + removes ambiguous borderline majority samples
        - class_weight: Used inside model (no resampling needed)
        
        WHY SMOTE ONLY ON TRAIN:
        Applying SMOTE on test data would be cheating — we're evaluating 
        on real-world distribution, not synthetic data.
        """
        logger.info(f"Before resampling: {y_train.value_counts().to_dict()}")

        if strategy == "smote":
            sampler = SMOTE(random_state=42, k_neighbors=5)
        elif strategy == "smotetomek":
            sampler = SMOTETomek(random_state=42)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        logger.info(f"After resampling: {pd.Series(y_resampled).value_counts().to_dict()}")

        return X_resampled, y_resampled

    def save_scaler(self, path: str = "models/scaler.pkl"):
        """Save scaler for use in production API."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.scaler, path)
        joblib.dump(self.feature_columns, path.replace("scaler", "feature_columns"))
        logger.info(f"Scaler saved to {path}")

    def run_pipeline(self, strategy: str = "smote"):
        """Full pipeline execution."""
        df = self.load_data()
        df = self.feature_engineering(df)
        X_train, X_test, y_train, y_test = self.split_data(df)
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        X_train_res, y_train_res = self.handle_imbalance(X_train_scaled, y_train, strategy)
        self.save_scaler()

        return X_train_res, X_test_scaled, y_train_res, y_test


if __name__ == "__main__":
    preprocessor = FraudDataPreprocessor("data/creditcard.csv")
    X_train, X_test, y_train, y_test = preprocessor.run_pipeline()
    print("Pipeline complete.")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
