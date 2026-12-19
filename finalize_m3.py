
"""
NestWorth ML Hackathon
M3 - Final Regression Model and OOF Predictions
"""

import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.linear_model import Ridge

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ARTIFACT_DIR,
    REPORT_DIR,
    SUBMISSION_DIR
)

from src.evaluation.metrics import regression_metrics
from src.evaluation.splitter import get_cv_splits

from src.features.m3_preprocessing import (
    load_regression_data
)

from experiment_m3_v2 import build_v2_pipeline


def main():

    start_time = time.time()

    print("=" * 70)
    print("M3 - FINAL REGRESSION MODEL")
    print("=" * 70)

    # 1. Load datasets

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X, y = load_regression_data()

    X_test = test_df.drop(
        columns=[
            ID_COLUMN,
            REGRESSION_TARGET,
            CLASSIFICATION_TARGET
        ],
        errors="ignore"
    )

    if set(X_test.columns) != set(X.columns):
        raise ValueError(
            "Train and test feature columns differ."
        )

    X_test = X_test[X.columns]

    assert train_df[ID_COLUMN].is_unique
    assert test_df[ID_COLUMN].is_unique

    print("\nTraining features:", X.shape)
    print("Test features:", X_test.shape)

    # 2. Create output directories

    artifact_dir = Path(ARTIFACT_DIR)
    report_dir = Path(REPORT_DIR)
    submission_dir = Path(SUBMISSION_DIR)

    for directory in [
        artifact_dir,
        report_dir,
        submission_dir
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # 3. Freeze final model configuration

    model = build_v2_pipeline(
        Ridge(alpha=100.0)
    )

    print("\nFinal model: Ridge Regression V2")
    print("Alpha: 100.0")

    # 4. Obtain common CV splits

    cv_splits = get_cv_splits(
        X,
        y,
        task="regression"
    )

    oof_predictions = np.full(
        len(X),
        np.nan
    )

    fold_assignments = np.full(
        len(X),
        -1,
        dtype=int
    )

    fold_results = []

    # 5. Generate out-of-fold predictions

    print("\nGenerating OOF predictions...")

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        fold_model = clone(model)

        fold_model.fit(
            X_train,
            y_train
        )

        predictions = fold_model.predict(
            X_val
        )

        assert np.isfinite(predictions).all()
        assert np.isnan(
            oof_predictions[val_idx]
        ).all()

        oof_predictions[val_idx] = predictions
        fold_assignments[val_idx] = fold

        metrics = regression_metrics(
            y_val,
            predictions
        )

        metrics["fold"] = fold

        fold_results.append(metrics)

        print(
            f"Fold {fold}: "
            f"R2={metrics['r2']:.6f}, "
            f"RMSE={metrics['rmse']:.4f}"
        )

    assert np.isfinite(oof_predictions).all()
    assert (fold_assignments > 0).all()

    # 6. Evaluate overall OOF performance

    oof_metrics = regression_metrics(
        y,
        oof_predictions
    )

    fold_df = pd.DataFrame(fold_results)

    print("\n" + "=" * 70)
    print("FINAL OOF PERFORMANCE")
    print("=" * 70)

    for metric, value in oof_metrics.items():

        print(
            f"{metric.upper()}: "
            f"{value:.6f}"
        )

    print(
        f"Mean fold R2: "
        f"{fold_df['r2'].mean():.6f}"
    )

    print(
        f"Fold R2 Std: "
        f"{fold_df['r2'].std(ddof=0):.6f}"
    )

    # 7. Save OOF predictions

    oof_df = pd.DataFrame({
        ID_COLUMN: train_df[ID_COLUMN].values,
        "fold": fold_assignments,
        "actual_price_lakh": y.values,
        "predicted_price_lakh": oof_predictions
    })

    oof_df.to_csv(
        report_dir / "m3_oof_predictions.csv",
        index=False
    )

    fold_df.to_csv(
        report_dir / "m3_final_fold_results.csv",
        index=False
    )

    # 8. Train final model on all training data

    print("\nTraining final model on all rows...")

    model.fit(X, y)

    # 9. Serialize complete pipeline

    model_path = (
        artifact_dir / "m3_ridge_v2.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print("Model saved:", model_path)

    # 10. Generate test predictions

    test_predictions = model.predict(
        X_test
    )

    assert np.isfinite(test_predictions).all()
    assert len(test_predictions) == len(test_df)

    prediction_df = pd.DataFrame({
        ID_COLUMN: test_df[ID_COLUMN].values,
        REGRESSION_TARGET: test_predictions
    })

    prediction_path = (
        submission_dir /
        "m3_regression_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print("\nTest prediction shape:",
          prediction_df.shape)

    print("\nPrediction statistics:")

    print(
        prediction_df[
            REGRESSION_TARGET
        ].describe()
    )

    print(
        "\nNegative or zero predictions:",
        int((test_predictions <= 0).sum())
    )

    # 11. Verify serialized model

    loaded_model = joblib.load(model_path)

    reloaded_predictions = (
        loaded_model.predict(X_test)
    )

    assert np.allclose(
        test_predictions,
        reloaded_predictions
    )

    print("\nModel reload verification: PASSED")

    # 12. Save final model metadata

    metadata = {
        "model_name": "Ridge_V2",
        "alpha": 100.0,
        "training_rows": len(X),
        "test_rows": len(X_test),
        "original_features": X.shape[1],
        "feature_version": "V2",
        "cv_folds": len(cv_splits),
        "mean_fold_r2": float(
            fold_df["r2"].mean()
        ),
        "fold_r2_std": float(
            fold_df["r2"].std(ddof=0)
        ),
        "oof_metrics": {
            key: float(value)
            for key, value in oof_metrics.items()
        },
        "validation_type":
            "development_cv_after_model_selection",
        "model_path": str(model_path),
        "prediction_path": str(prediction_path)
    }

    with open(
        report_dir / "m3_final_metadata.json",
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("M3 FINALIZATION COMPLETED")
    print("=" * 70)

    print("OOF predictions:", len(oof_predictions))
    print("Test predictions:", len(test_predictions))

    print(
        f"Total time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
