
"""
NestWorth - Regression Family Experiments

Compares:
1. Linear Regression
2. Polynomial Regression (degree 2)
3. Ridge Regression
4. Lasso Regression
5. Elastic Net

Also compares raw and log1p-transformed targets.

All preprocessing and feature transformations are fitted
inside sklearn pipelines during cross-validation.
"""

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from src.config import REPORT_DIR
from src.features.m3_preprocessing import (
    load_regression_data,
    get_feature_columns,
    get_m3_preprocessor
)

from src.evaluation.comparison import evaluate_cv
from src.evaluation.splitter import get_cv_splits


RANDOM_STATE = 42
N_SPLITS = 5


# ==================================================
# 1. POLYNOMIAL PREPROCESSOR
# ==================================================

def build_polynomial_preprocessor(X):

    numerical_features, categorical_features = (
        get_feature_columns(X)
    )

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "polynomial",
            PolynomialFeatures(
                degree=2,
                include_bias=False
            )
        )
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features)
        ],
        remainder="drop",
        sparse_threshold=0
    )


# ==================================================
# 2. MODEL REGISTRY
# ==================================================

def get_model_registry():

    return {
        "LinearRegression": LinearRegression(),

        "PolynomialRegression_Degree2": LinearRegression(),

        "Ridge": Ridge(alpha=1.0),

        "Lasso": Lasso(
            alpha=0.1,
            max_iter=20000
        ),

        "ElasticNet": ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=20000
        )
    }


# ==================================================
# 3. PIPELINE BUILDER
# ==================================================

def build_pipeline(model_name, model, X):

    if model_name == "PolynomialRegression_Degree2":
        preprocessor = build_polynomial_preprocessor(X)
    else:
        preprocessor = get_m3_preprocessor(X)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", clone(model))
    ])


def build_target_model(pipeline, target_type):

    if target_type == "raw":
        return pipeline

    if target_type == "log":
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True
        )

    raise ValueError("Target type must be raw or log.")


# ==================================================
# 4. CROSS-VALIDATION EXPERIMENT
# ==================================================

def run_regression_experiments():

    print("=" * 70)
    print("NESTWORTH - REGRESSION FAMILY EXPERIMENTS")
    print("=" * 70)

    X, y = load_regression_data()

    print("\nFeatures:", X.shape)
    print("Target:", y.shape)
    print("Cross-validation folds:", N_SPLITS)

    if (y <= -1).any():
        raise ValueError(
            "log1p target transformation requires target values > -1."
        )

    models = get_model_registry()

    cv_splits = get_cv_splits(
        X,
        y,
        task="regression"
    )

    summaries = []
    fold_outputs = []

    for model_name, model in models.items():

        for target_type in ["raw", "log"]:

            print("\n" + "-" * 60)
            print(f"Model: {model_name}")
            print(f"Target: {target_type}")

            pipeline = build_pipeline(
                model_name,
                model,
                X
            )

            estimator = build_target_model(
                pipeline,
                target_type
            )

            fold_results, summary = evaluate_cv(
                model=estimator,
                X=X,
                y=y,
                task="regression",
                model_name=f"{model_name}_{target_type}",
                cv_splits=cv_splits
            )

            summary["base_model"] = model_name
            summary["target_type"] = target_type

            summaries.append(summary)

            fold_results["model_name"] = model_name
            fold_results["target_type"] = target_type

            fold_outputs.append(fold_results)

            print(
                f"Mean R2: {summary['r2_mean']:.5f}"
            )

            print(
                f"Mean RMSE: {summary['rmse_mean']:.5f}"
            )

            print(
                f"Mean MAE: {summary['mae_mean']:.5f}"
            )

    results = pd.DataFrame(summaries)

    results = results.sort_values(
        by=["r2_mean", "rmse_mean"],
        ascending=[False, True]
    ).reset_index(drop=True)

    folds_df = pd.concat(
        fold_outputs,
        ignore_index=True
    )

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        report_dir / "regression_family_results.csv",
        index=False
    )

    folds_df.to_csv(
        report_dir / "regression_family_folds.csv",
        index=False
    )

    # Raw versus log comparison
    target_comparison = results.pivot(
        index="base_model",
        columns="target_type",
        values=["r2_mean", "rmse_mean", "mae_mean"]
    )

    target_comparison.to_csv(
        report_dir / "regression_target_comparison.csv"
    )

    print("\n" + "=" * 70)
    print("REGRESSION FAMILY LEADERBOARD")
    print("=" * 70)

    print(
        results[
            [
                "model_name",
                "target_type",
                "r2_mean",
                "rmse_mean",
                "mae_mean"
            ]
        ].to_string(index=False)
    )

    print("\nSaved reports:")
    print(report_dir / "regression_family_results.csv")
    print(report_dir / "regression_family_folds.csv")
    print(report_dir / "regression_target_comparison.csv")

    return results


# ==================================================
# 5. COEFFICIENT INTERPRETATION
# ==================================================

def export_coefficients():

    print("\nGenerating coefficient interpretation report...")

    X, y = load_regression_data()

    models = get_model_registry()

    coefficient_rows = []

    for model_name, model in models.items():

        pipeline = build_pipeline(
            model_name,
            model,
            X
        )

        # Fit on complete training data for interpretation only.
        pipeline.fit(X, y)

        fitted_preprocessor = pipeline.named_steps["preprocessor"]
        fitted_model = pipeline.named_steps["model"]

        feature_names = fitted_preprocessor.get_feature_names_out()

        if not hasattr(fitted_model, "coef_"):
            continue

        coefficients = np.asarray(
            fitted_model.coef_
        ).ravel()

        for feature_name, coefficient in zip(
            feature_names,
            coefficients
        ):

            coefficient_rows.append({
                "model_name": model_name,
                "feature": feature_name,
                "coefficient": float(coefficient),
                "absolute_coefficient": abs(float(coefficient))
            })

    coefficients_df = pd.DataFrame(coefficient_rows)

    coefficients_df = coefficients_df.sort_values(
        ["model_name", "absolute_coefficient"],
        ascending=[True, False]
    )

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    coefficients_df.to_csv(
        report_dir / "regression_coefficients.csv",
        index=False
    )

    print("Saved:", report_dir / "regression_coefficients.csv")

    return coefficients_df


# ==================================================
# 6. MAIN
# ==================================================

if __name__ == "__main__":

    results = run_regression_experiments()

    coefficients = export_coefficients()

    print("\nTop coefficients by model:")

    for model_name in coefficients["model_name"].unique():

        print(f"\n{model_name}")

        print(
            coefficients[
                coefficients["model_name"] == model_name
            ][["feature", "coefficient"]]
            .head(5)
            .to_string(index=False)
        )

    print("\nAll regression family experiments completed.")
