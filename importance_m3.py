
"""
NestWorth ML Hackathon
M3 - Final Model Interpretation
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src.config import (
    ARTIFACT_DIR,
    REPORT_DIR,
    RANDOM_STATE
)

from src.features.m3_preprocessing import (
    load_regression_data
)

from src.evaluation.splitter import get_cv_splits


def main():

    print("=" * 70)
    print("M3 - MODEL INTERPRETATION")
    print("=" * 70)

    report_dir = Path(REPORT_DIR)

    # 1. Load final trained pipeline

    model = joblib.load(
        Path(ARTIFACT_DIR) /
        "m3_ridge_v2.joblib"
    )

    X, y = load_regression_data()

    # 2. Extract transformed feature names

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    ridge = model.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = ridge.coef_.ravel()

    assert len(feature_names) == len(coefficients)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "absolute_coefficient": np.abs(
            coefficients
        )
    })

    importance_df = importance_df.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    importance_df.to_csv(
        report_dir /
        "m3_coefficient_importance.csv",
        index=False
    )

    print("\nTop 15 transformed features:")

    print(
        importance_df.head(15)
        .to_string(index=False)
    )

    # 3. Coefficient importance plot

    sns.set_theme(style="whitegrid")

    top_features = importance_df.head(20)

    plt.figure(figsize=(12, 9))

    sns.barplot(
        data=top_features,
        x="absolute_coefficient",
        y="feature",
        color="steelblue"
    )

    plt.title(
        "NestWorth M3 - Ridge V2 Coefficient Magnitudes"
    )

    plt.xlabel("Absolute Ridge Coefficient")
    plt.ylabel("Transformed Feature")
    plt.tight_layout()

    plt.savefig(
        report_dir /
        "m3_coefficient_importance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 4. Cross-validated permutation importance

    print("\nCalculating permutation importance...")

    cv_splits = get_cv_splits(
        X, y, task="regression"
    )

    permutation_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits, start=1
    ):

        fold_model = clone(model)

        fold_model.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        result = permutation_importance(
            fold_model,
            X.iloc[val_idx],
            y.iloc[val_idx],
            scoring="r2",
            n_repeats=5,
            random_state=RANDOM_STATE + fold,
            n_jobs=1
        )

        permutation_results.append(
            result.importances_mean
        )

        print(f"Fold {fold}: completed")

    permutation_results = np.array(
        permutation_results
    )

    permutation_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean":
            permutation_results.mean(axis=0),
        "importance_std":
            permutation_results.std(axis=0)
    })

    permutation_df = permutation_df.sort_values(
        "importance_mean",
        ascending=False
    )

    permutation_df.to_csv(
        report_dir /
        "m3_permutation_importance.csv",
        index=False
    )

    print("\nOriginal feature importance:")

    print(
        permutation_df.to_string(index=False)
    )

    # 5. Permutation importance plot

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=permutation_df,
        x="importance_mean",
        y="feature",
        color="teal"
    )

    plt.title(
        "NestWorth M3 - CV Permutation Importance"
    )

    plt.xlabel("Mean Decrease in Validation R2")
    plt.ylabel("Original Feature")
    plt.tight_layout()

    plt.savefig(
        report_dir /
        "m3_permutation_importance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 6. Load OOF predictions

    oof = pd.read_csv(
        report_dir /
        "m3_oof_predictions.csv"
    )

    actual = oof["actual_price_lakh"]
    predicted = oof["predicted_price_lakh"]

    residuals = actual - predicted

    # 7. Actual vs predicted plot

    plt.figure(figsize=(8, 8))

    plt.scatter(
        actual,
        predicted,
        alpha=0.35,
        s=15
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Price (Lakh)")
    plt.ylabel("Predicted Price (Lakh)")

    plt.title(
        "NestWorth M3 - Actual vs Predicted (OOF)"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        report_dir /
        "m3_actual_vs_predicted.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 8. Residual distribution

    plt.figure(figsize=(10, 6))

    sns.histplot(
        residuals,
        bins=40,
        kde=True
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Actual - Predicted Price (Lakh)")
    plt.ylabel("Frequency")

    plt.title(
        "NestWorth M3 - OOF Residual Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        report_dir /
        "m3_residual_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 9. Residual statistics

    print("\nResidual statistics:")

    print(residuals.describe())

    print(
        f"\nMean residual: "
        f"{residuals.mean():.6f}"
    )

    print(
        f"Median residual: "
        f"{residuals.median():.6f}"
    )

    print("\n" + "=" * 70)
    print("MODEL INTERPRETATION COMPLETED")
    print("=" * 70)

    print("All reports saved in:", report_dir)


if __name__ == "__main__":
    main()
