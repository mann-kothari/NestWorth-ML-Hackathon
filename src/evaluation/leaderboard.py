
"""
NestWorth - Unified Regression Leaderboard

Compares sklearn-compatible regression pipelines
using identical cross-validation folds.
"""

import pandas as pd

from pathlib import Path

from src.config import (
    TRAIN_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    REPORT_DIR,
    RANDOM_STATE,
    N_SPLITS,
)

from src.evaluation.comparison import evaluate_cv
from src.evaluation.splitter import get_cv_splits

from src.models.regression import get_regression_models
from src.models.trees import get_tree_models

from src.features.preprocessing import get_preprocessor
from src.features.m3_features import M3FeatureEngineer
from src.models.m4_features import M4FeatureEngineer

from src.features.m3_preprocessing import get_m3_preprocessor
from experiment_m3_v2 import build_v2_pipeline

from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


def load_training_data():

    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = df[REGRESSION_TARGET]

    return X, y

def get_m4_preprocessor():
    numeric_pipeline = SimpleImputer(strategy="median")

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, make_column_selector(dtype_include="number")),
        ("cat", categorical_pipeline, make_column_selector(dtype_include="object")),
    ])

def build_model_registry(X):

    registry = {}

    # M3 baseline models
    for name, model in get_regression_models().items():

        registry[f"M3_{name}"] = Pipeline([
            ("preprocessor", get_preprocessor("linear")),
            ("model", clone(model)),
        ])

    # M3 optimized Ridge V2
    registry["M3_Ridge_V2"] = build_v2_pipeline(
        Ridge(alpha=100.0)
    )

    # M4 tree and bagging models
    for name, model in get_tree_models().items():

        registry[f"M4_{name}"] = Pipeline([
            ("feature_engineering", M4FeatureEngineer()),
            ("preprocessor", get_m4_preprocessor()),
            ("model", clone(model)),
        ])

    return registry


def run_leaderboard():

    print("=" * 70)
    print("NESTWORTH - UNIFIED REGRESSION LEADERBOARD")
    print("=" * 70)

    X, y = load_training_data()

    print("Training features:", X.shape)
    print("Training target:", y.shape)

    # Generate one common set of folds
    cv_splits = get_cv_splits(
        X,
        y,
        task="regression",
    )

    print("CV folds:", len(cv_splits))

    models = build_model_registry(X)

    summaries = []
    fold_results = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("Evaluating:", name)

        folds, summary = evaluate_cv(
            model=model,
            X=X,
            y=y,
            task="regression",
            model_name=name,
            cv_splits=cv_splits,
        )

        summaries.append(summary)
        fold_results[name] = folds

        print(f"Mean R2: {summary['r2_mean']:.5f}")
        print(f"Mean RMSE: {summary['rmse_mean']:.5f}")
        print(f"Mean MAE: {summary['mae_mean']:.5f}")

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        by=["r2_mean", "rmse_mean"],
        ascending=[False, True],
    ).reset_index(drop=True)

    # Save reports
    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    leaderboard.to_csv(
        report_dir / "unified_regression_leaderboard.csv",
        index=False,
    )

    for name, folds in fold_results.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        folds.to_csv(
            report_dir / f"{safe_name}_folds.csv",
            index=False,
        )

    print("\n" + "=" * 70)
    print("FINAL REGRESSION LEADERBOARD")
    print("=" * 70)

    print(
        leaderboard[
            [
                "model_name",
                "r2_mean",
                "r2_std",
                "rmse_mean",
                "mae_mean",
                "mape_mean",
            ]
        ].to_string(index=False)
    )

    print("\nSaved: reports/unified_regression_leaderboard.csv")

    return leaderboard


if __name__ == "__main__":
    run_leaderboard()
