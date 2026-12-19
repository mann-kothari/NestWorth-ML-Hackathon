
"""
NestWorth - ANN Classification Evaluation

Evaluates ANN architectures using common stratified CV folds.
Preprocessing is fitted separately inside every fold.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    REPORT_DIR,
    RANDOM_STATE,
)

from src.features.preprocessing import get_preprocessor
from src.evaluation.metrics import classification_metrics
from src.evaluation.splitter import get_cv_splits
from src.models.ann import get_ann_models, get_callbacks


def load_data():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = df[CLASSIFICATION_TARGET]

    return X, y


def evaluate_ann_cv(
    X,
    y,
    architecture="ANN_Baseline",
    cv_splits=None,
    epochs=100,
    batch_size=32,
):
    if cv_splits is None:
        cv_splits = get_cv_splits(
            X, y, task="classification"
        )

    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(
        cv_splits, start=1
    ):
        print(f"\n{architecture} - Fold {fold}/{len(cv_splits)}")

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        # Keep CV validation data completely separate.
        X_fit, X_early, y_fit, y_early = train_test_split(
            X_train,
            y_train,
            test_size=0.15,
            random_state=RANDOM_STATE,
            stratify=y_train,
        )

        preprocessor = get_preprocessor("ann")

        X_fit_processed = preprocessor.fit_transform(X_fit)
        X_early_processed = preprocessor.transform(X_early)
        X_valid_processed = preprocessor.transform(X_valid)

        # Clear previous fold's TensorFlow graph.
        import tensorflow as tf
        tf.keras.backend.clear_session()

        input_dim = X_fit_processed.shape[1]

        ann_models = get_ann_models(
            input_dim=input_dim,
            task="classification",
        )

        model = ann_models[architecture]

        model.fit(
            X_fit_processed,
            y_fit,
            validation_data=(X_early_processed, y_early),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=get_callbacks(
                task="classification",
                patience=12,
            ),
            verbose=0,
        )

        probabilities = model.predict(
            X_valid_processed,
            verbose=0,
        ).ravel()

        scores = classification_metrics(
            y_valid,
            probabilities,
        )

        scores["fold"] = fold
        fold_results.append(scores)

        print(
            f"ROC-AUC: {scores['roc_auc']:.5f} | "
            f"Accuracy: {scores['accuracy']:.5f} | "
            f"F1: {scores['f1']:.5f}"
        )

        del model

    results = pd.DataFrame(fold_results)

    summary = {}

    for column in results.columns:
        if column == "fold":
            continue

        summary[f"{column}_mean"] = results[column].mean()
        summary[f"{column}_std"] = results[column].std()

    summary["model_name"] = architecture
    summary["task"] = "classification"

    return results, summary


def run_ann_classification():

    X, y = load_data()

    cv_splits = get_cv_splits(
        X, y, task="classification"
    )

    architectures = [
        "ANN_Baseline",
        "ANN_Deep",
        "ANN_Regularized",
    ]

    summaries = []

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    for architecture in architectures:

        folds, summary = evaluate_ann_cv(
            X,
            y,
            architecture=architecture,
            cv_splits=cv_splits,
        )

        summaries.append(summary)

        folds.to_csv(
            report_dir / f"{architecture.lower()}_folds.csv",
            index=False,
        )

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        by="roc_auc_mean",
        ascending=False,
    ).reset_index(drop=True)

    leaderboard.to_csv(
        report_dir / "ann_classification_leaderboard.csv",
        index=False,
    )

    print("\nANN CLASSIFICATION RESULTS")
    print(
        leaderboard[
            [
                "model_name",
                "roc_auc_mean",
                "roc_auc_std",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
            ]
        ].to_string(index=False)
    )

    return leaderboard


if __name__ == "__main__":
    run_ann_classification()

