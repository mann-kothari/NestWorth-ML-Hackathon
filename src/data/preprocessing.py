"""Leakage-safe NestWorth preprocessing (scikit-learn >= 1.2).

Split rows before fitting. Place ``get_preprocessor()`` before an estimator in
a Pipeline so cross-validation fits imputers, encoders and scalers per fold.
Neither target is an input: inference availability is not documented locally.
No rows are removed, and neither features nor targets are clipped.
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import ID_COLUMN, REGRESSION_TARGET, CLASSIFICATION_TARGET

Task = Literal["regression", "classification"]
NUMERIC = [
    "area_sqft", "bhk", "bathrooms", "floor", "total_floors", "age_years",
    "parking_slots", "metro_km", "school_rating", "amenities_score", "listing_month",
]
CATEGORICAL = ["locality", "furnishing", "facing", "builder_grade"]
FEATURES = NUMERIC + CATEGORICAL
ENGINEERED = [
    "area_per_bhk", "floor_ratio", "bathroom_per_bhk", "metro_accessibility",
    "log_area", "school_rating_missing", "month_sin", "month_cos",
]
TARGETS = {"regression": REGRESSION_TARGET, "classification": CLASSIFICATION_TARGET}


def validate_schema(data: pd.DataFrame, require_id: bool = True) -> None:
    """Check required fields, numeric types and finite observed values.

    Missing feature values are allowed. Extra columns are ignored by the
    transformer. IDs, when required, must be present, unique and nonmissing.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names")
    required = FEATURES + ([ID_COLUMN] if require_id else [])
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if require_id and (data[ID_COLUMN].isna().any() or data[ID_COLUMN].duplicated().any()):
        raise ValueError("IDs must be nonmissing and unique")
    for column in NUMERIC:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"{column} must be numeric")
        values = data[column].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{column} contains infinity")
        if (values < 0).any():
            raise ValueError(f"{column} contains negative values")
    month = data["listing_month"].dropna()
    if not (month.between(1, 12) & (month % 1 == 0)).all():
        raise ValueError("listing_month must be an integer from 1 to 12")
    for column in CATEGORICAL:
        if not data[column].dropna().map(lambda value: isinstance(value, str)).all():
            raise TypeError(f"{column} must contain strings or missing values")


def split_dataset(
    data: pd.DataFrame, task: Task = "regression", require_target: bool = True,
) -> tuple[pd.Series, pd.DataFrame, pd.Series | None]:
    """Return independent copies of IDs, features and the selected target.

    Use require_target=False for inference. Both targets are always excluded
    from features, even when supplied in the input frame.
    """
    if task not in TARGETS:
        raise ValueError(f"Unknown task: {task}")
    validate_schema(data)
    target = TARGETS[task]
    y = None
    if require_target:
        if target not in data:
            raise ValueError(f"Missing target: {target}")
        y = data[target].copy()
        if not pd.api.types.is_numeric_dtype(y) or y.isna().any():
            raise ValueError("Target must be numeric and nonmissing")
        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError("Target must be finite")
        if task == "classification" and not y.isin([0, 1]).all():
            raise ValueError("sold_30d must be binary")
    return data[ID_COLUMN].copy(), data[FEATURES].copy(), y


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Select safe inputs and optionally compute the eight EDA candidates.

    Undefined ratios (zero denominators) become missing values for subsequent
    training-fold median imputation. Missingness is recorded before imputation.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureEngineer":
        validate_schema(X, require_id=False)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a fresh frame with deterministic, target-free features."""
        check_is_fitted(self, "feature_names_in_")
        validate_schema(X, require_id=False)
        result = X[FEATURES].copy()
        for column in NUMERIC:
            result[column] = result[column].to_numpy(dtype=float, na_value=np.nan)
        for column in CATEGORICAL:
            result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
        if self.enabled:
            bhk = result["bhk"].replace(0, np.nan)
            result["area_per_bhk"] = result["area_sqft"] / bhk
            result["floor_ratio"] = result["floor"] / result["total_floors"].replace(0, np.nan)
            result["bathroom_per_bhk"] = result["bathrooms"] / bhk
            result["metro_accessibility"] = 1 / (1 + result["metro_km"])
            result["log_area"] = np.log1p(result["area_sqft"])
            result["school_rating_missing"] = result["school_rating"].isna().astype(float)
            angle = 2 * np.pi * result["listing_month"] / 12
            result["month_sin"] = np.sin(angle)
            result["month_cos"] = np.cos(angle)
        return result

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return names in transformation order."""
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(FEATURES + (ENGINEERED if self.enabled else []), dtype=object)


def get_preprocessor(
    model_type: Literal["tree", "linear", "ann"] = "tree",
    engineered_features: bool = False,
) -> Pipeline:
    """Build an unfitted, joblib-compatible pipeline for either task.

    Numeric medians are learned only by fit; entirely missing numeric columns
    use zero. Categorical missingness uses a constant and unseen categories
    encode as all zeros. Linear/ANN inputs are standardized; trees are not.
    Enable engineered_features to evaluate the eight EDA candidates.
    Call fit_transform only on training rows, then transform on other splits.
    """
    if model_type not in {"tree", "linear", "ann"}:
        raise ValueError(f"Unknown model_type: {model_type}")
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model_type != "tree":
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC + (ENGINEERED if engineered_features else [])),
        ("categorical", categorical, CATEGORICAL),
    ], remainder="drop")
    return Pipeline([("features", FeatureEngineer(engineered_features)), ("columns", columns)])
