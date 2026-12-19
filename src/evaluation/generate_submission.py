
"""
NestWorth - Final Test Prediction and Submission

Trains the selected regression and classification models
on the complete training dataset and generates predictions
for the held-out test dataset.
"""

import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    SAMPLE_SUBMISSION_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    SUBMISSION_DIR,
)

from src.evaluation.leaderboard import load_training_data
from src.evaluation.leaderboard import build_v2_pipeline

from src.models.classification import get_classification_models
from src.features.preprocessing import get_preprocessor


def main():

    print("=" * 70)
    print("NESTWORTH - FINAL TEST PREDICTION")
    print("=" * 70)

    # ------------------------------------------------
    # 1. Load datasets
    # ------------------------------------------------

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    sample_df = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    X_train, y_reg = load_training_data()

    y_clf = train_df[CLASSIFICATION_TARGET]

    X_test = test_df.drop(columns=[ID_COLUMN])

    print("\nTraining features:", X_train.shape)
    print("Test features:", X_test.shape)

    # ------------------------------------------------
    # 2. Validate feature columns
    # ------------------------------------------------

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and test feature columns do not match."
        )

    if len(test_df) != len(sample_df):
        raise ValueError(
            "Test row count does not match sample submission."
        )

    # ------------------------------------------------
    # 3. Final regression model
    # ------------------------------------------------

    print("\nTraining final regression model...")

    regression_model = build_v2_pipeline(
        Ridge(alpha=100.0)
    )

    regression_model.fit(X_train, y_reg)

    price_predictions = regression_model.predict(X_test)

    print("Regression training completed.")

    # ------------------------------------------------
    # 4. Final classification model
    # ------------------------------------------------

    print("\nTraining final classification model...")

    classification_models = get_classification_models()

    classifier = classification_models["GradientBoosting"]

    classification_pipeline = Pipeline([
        ("preprocessor", get_preprocessor("tree")),
        ("model", classifier),
    ])

    classification_pipeline.fit(X_train, y_clf)

    sale_probabilities = classification_pipeline.predict_proba(
        X_test
    )[:, 1]

    print("Classification training completed.")

    # ------------------------------------------------
    # 5. Generate submission
    # ------------------------------------------------

    submission = pd.DataFrame({
        ID_COLUMN: test_df[ID_COLUMN],
        REGRESSION_TARGET: price_predictions,
        CLASSIFICATION_TARGET: sale_probabilities,
    })

    # Preserve exact sample submission column order
    submission = submission[sample_df.columns.tolist()]

    # ------------------------------------------------
    # 6. Validate predictions
    # ------------------------------------------------

    if len(submission) != len(sample_df):
        raise ValueError("Incorrect submission row count.")

    if submission.isnull().any().any():
        raise ValueError("Submission contains missing values.")

    if submission[ID_COLUMN].tolist() != test_df[ID_COLUMN].tolist():
        raise ValueError("Submission IDs do not match test IDs.")

    if not submission[CLASSIFICATION_TARGET].between(0, 1).all():
        raise ValueError("Classification probabilities outside [0, 1].")

    if not (submission[REGRESSION_TARGET] > 0).all():
        raise ValueError("Non-positive house price predictions found.")

    # ------------------------------------------------
    # 7. Save submission
    # ------------------------------------------------

    output_dir = Path(SUBMISSION_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "nestworth_final_submission.csv"

    submission.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("SUBMISSION GENERATED SUCCESSFULLY")
    print("=" * 70)

    print("\nOutput:", output_path)
    print("Rows:", len(submission))
    print("Columns:", submission.columns.tolist())

    print("\nPrediction summary:")
    print(submission.describe())

    print("\nSubmission preview:")
    print(submission.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
