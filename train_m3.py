
"""
NestWorth ML Hackathon
M3 - Baseline Regression Training
"""

import time
from pathlib import Path

from src.features.m3_preprocessing import (
    load_regression_data,
    get_m3_preprocessor
)

from src.models.regression import (
    evaluate_regression_models
)

from src.config import REPORT_DIR, N_SPLITS


def main():

    start_time = time.time()

    print("=" * 70)
    print("NESTWORTH - M3 REGRESSION TRAINING")
    print("=" * 70)

    # 1. Load dataset

    X, y = load_regression_data()

    print("\nDataset loaded successfully")
    print("Features:", X.shape)
    print("Target:", y.shape)
    print("CV folds:", N_SPLITS)

    # 2. Build unfitted preprocessor

    preprocessor = get_m3_preprocessor(X)

    # 3. Evaluate regression models

    leaderboard, fold_results = (
        evaluate_regression_models(
            X=X,
            y=y,
            preprocessor=preprocessor,
            save_results=False
        )
    )

    # 4. Display model comparison

    print("\n" + "=" * 70)
    print("BASELINE REGRESSION LEADERBOARD")
    print("=" * 70)

    columns = [
        "model_name",
        "r2_mean",
        "r2_std",
        "rmse_mean",
        "mae_mean",
        "mape_mean"
    ]

    print(
        leaderboard[columns].to_string(
            index=False
        )
    )

    # 5. Save results

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    leaderboard.to_csv(
        report_dir / "m3_baseline_results.csv",
        index=False
    )

    for model_name, results in fold_results.items():

        results.to_csv(
            report_dir / f"m3_{model_name}_folds.csv",
            index=False
        )

    # 6. Display best model

    best = leaderboard.iloc[0]

    print("\n" + "=" * 70)
    print("BEST BASELINE MODEL")
    print("=" * 70)

    print("Model:", best["model_name"])
    print(f"R2: {best['r2_mean']:.6f}")
    print(f"R2 Std: {best['r2_std']:.6f}")
    print(f"RMSE: {best['rmse_mean']:.4f}")
    print(f"MAE: {best['mae_mean']:.4f}")
    print(f"MAPE: {best['mape_mean']:.4f}%")

    elapsed = time.time() - start_time

    print(f"\nTraining time: {elapsed:.2f} seconds")
    print("Results saved in reports/")
    print("Baseline training completed!")


if __name__ == "__main__":
    main()
