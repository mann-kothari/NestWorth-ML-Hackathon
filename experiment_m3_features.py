
"""
NestWorth ML Hackathon
M3 - Feature Engineering Experiment
"""

import time
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline

from src.config import REPORT_DIR

from src.features.m3_preprocessing import (
    load_regression_data,
    get_m3_preprocessor
)

from src.features.m3_features import (
    M3FeatureEngineer
)

from src.models.regression import (
    evaluate_regression_models
)


def main():

    start_time = time.time()

    print("=" * 70)
    print("M3 - FEATURE ENGINEERING EXPERIMENT")
    print("=" * 70)

    # 1. Load original dataset

    X, y = load_regression_data()

    # 2. Identify engineered feature columns

    engineer = M3FeatureEngineer()
    X_engineered = engineer.fit_transform(X)

    print("\nOriginal features:", X.shape)
    print("Engineered features:", X_engineered.shape)

    # 3. Build preprocessing pipeline

    preprocessor = Pipeline([
        ("feature_engineering", M3FeatureEngineer()),
        (
            "preprocessing",
            get_m3_preprocessor(X_engineered)
        )
    ])

    # 4. Evaluate engineered features

    leaderboard, fold_results = (
        evaluate_regression_models(
            X=X,
            y=y,
            preprocessor=preprocessor,
            save_results=False
        )
    )

    # 5. Load original baseline results

    report_dir = Path(REPORT_DIR)

    baseline = pd.read_csv(
        report_dir / "m3_baseline_results.csv"
    )

    # 6. Compare baseline and engineered scores

    comparison = baseline[
        ["model_name", "r2_mean", "rmse_mean"]
    ].merge(
        leaderboard[
            ["model_name", "r2_mean", "rmse_mean"]
        ],
        on="model_name",
        suffixes=("_baseline", "_engineered")
    )

    comparison["r2_improvement"] = (
        comparison["r2_mean_engineered"]
        - comparison["r2_mean_baseline"]
    )

    comparison["rmse_reduction"] = (
        comparison["rmse_mean_baseline"]
        - comparison["rmse_mean_engineered"]
    )

    comparison = comparison.sort_values(
        "r2_mean_engineered",
        ascending=False
    )

    # 7. Display results

    print("\n" + "=" * 70)
    print("ENGINEERED FEATURE LEADERBOARD")
    print("=" * 70)

    print(
        leaderboard[
            [
                "model_name",
                "r2_mean",
                "r2_std",
                "rmse_mean",
                "mae_mean",
                "mape_mean"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BASELINE VS ENGINEERED FEATURES")
    print("=" * 70)

    print(comparison.to_string(index=False))

    # 8. Save experiment reports

    leaderboard.to_csv(
        report_dir / "m3_engineered_results.csv",
        index=False
    )

    comparison.to_csv(
        report_dir / "m3_feature_comparison.csv",
        index=False
    )

    for model_name, results in fold_results.items():

        results.to_csv(
            report_dir / f"m3_engineered_{model_name}_folds.csv",
            index=False
        )

    # 9. Display best engineered model

    best = leaderboard.iloc[0]

    print("\nBest engineered model:", best["model_name"])
    print(f"Best engineered R2: {best['r2_mean']:.6f}")

    best_baseline = baseline["r2_mean"].max()

    improvement = best["r2_mean"] - best_baseline

    print(f"Best baseline R2: {best_baseline:.6f}")
    print(f"Overall R2 improvement: {improvement:+.6f}")

    print(
        f"\nExperiment time: "
        f"{time.time() - start_time:.2f} seconds"
    )

    print("Feature engineering experiment completed!")


if __name__ == "__main__":
    main()
