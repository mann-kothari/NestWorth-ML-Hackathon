
"""
NestWorth - Shared Preprocessing Module

Supports:
    1. Linear models
    2. Tree and boosting models
    3. Artificial Neural Networks

All preprocessing is performed inside sklearn Pipelines
to prevent data leakage during cross-validation.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)


# ==========================================
# FEATURE DEFINITIONS
# ==========================================

NUMERICAL_FEATURES = [
    "area_sqft",
    "bhk",
    "bathrooms",
    "floor",
    "total_floors",
    "age_years",
    "parking_slots",
    "metro_km",
    "school_rating",
    "amenities_score",
    "listing_month"
]

CATEGORICAL_FEATURES = [
    "locality",
    "furnishing",
    "facing",
    "builder_grade"
]


# ==========================================
# PREPROCESSOR FACTORY
# ==========================================

def get_preprocessor(model_type="tree"):
    """
    Return an unfitted preprocessing ColumnTransformer.

    Parameters
    ----------
    model_type : str
        Supported values:
            - linear
            - tree
            - ann

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer.
    """

    model_type = model_type.lower().strip()

    supported_types = ["linear", "tree", "ann"]

    if model_type not in supported_types:
        raise ValueError(
            f"Unsupported model_type: {model_type}. "
            f"Choose from {supported_types}"
        )

    # --------------------------------------
    # Numerical pipeline
    # --------------------------------------

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    # Scaling for linear models and ANN
    if model_type in ["linear", "ann"]:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    # --------------------------------------
    # Categorical pipeline
    # --------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # --------------------------------------
    # Combine both pipelines
    # --------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor
