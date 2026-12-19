
"""
NestWorth ML Hackathon
M3 - Regression Preprocessing
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from src.config import (
    TRAIN_PATH,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN
)


# ==========================================
# 1. Load Regression Data
# ==========================================

def load_regression_data():

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(
        columns=[
            ID_COLUMN,
            REGRESSION_TARGET,
            CLASSIFICATION_TARGET
        ]
    )

    y = df[REGRESSION_TARGET].copy()

    return X, y


# ==========================================
# 2. Identify Feature Types
# ==========================================

def get_feature_columns(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    return numerical_features, categorical_features


# ==========================================
# 3. Build Regression Preprocessor
# ==========================================

def get_m3_preprocessor(X):

    numerical_features, categorical_features = (
        get_feature_columns(X)
    )

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],
        remainder="drop",
        sparse_threshold=0
    )

    return preprocessor
