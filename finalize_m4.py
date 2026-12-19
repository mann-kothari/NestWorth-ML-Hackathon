
"""
NestWorth - M4 Final Model and Test Predictions
"""

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.base import clone

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
)


def main():

    train = pd.read_csv(
        "data/raw/nestworth_train.csv"
    )

    test = pd.read_csv(
        "data/raw/nestworth_test.csv"
    )

    X = train.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = train[REGRESSION_TARGET]

    missing_columns = set(X.columns) - set(test.columns)

    if missing_columns:
        raise ValueError(
            f"Missing test features: {missing_columns}"
        )

    X_test = test[X.columns].copy()

    print("Training records:", len(X))
    print("Test records:", len(X_test))
    print("Input features:", X.shape[1])

    # Load selected ensemble configuration
    selected_model = joblib.load(
        "artifacts/m4_best_ensemble.joblib"
    )

    # Clone and retrain using complete training data
    final_model = clone(selected_model)

    print("\nTraining final M4 ensemble...")

    final_model.fit(X, y)

    print("Generating test predictions...")

    predictions = final_model.predict(X_test)

    assert len(predictions) == len(test)
    assert np.isfinite(predictions).all()
    assert test[ID_COLUMN].is_unique

    Path("artifacts").mkdir(exist_ok=True)
    Path("submissions").mkdir(exist_ok=True)

    joblib.dump(
        final_model,
        "artifacts/m4_final_model.joblib",
        compress=3,
    )

    submission = pd.DataFrame({
        ID_COLUMN: test[ID_COLUMN],
        REGRESSION_TARGET: predictions,
    })

    submission.to_csv(
        "submissions/m4_regression_predictions.csv",
        index=False,
    )

    print("\nPrediction preview:")
    print(submission.head())

    print("\nPrediction statistics:")
    print(submission[REGRESSION_TARGET].describe())

    print("\nFinal model saved successfully.")
    print("Test predictions saved successfully.")


if __name__ == "__main__":
    main()
