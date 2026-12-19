
import numpy as np
import pandas as pd

from sklearn.base import clone

from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics
)

from src.evaluation.splitter import get_cv_splits


def evaluate_cv(
    model,
    X,
    y,
    task,
    model_name,
    cv_splits=None
):
    """
    Evaluate a model using common CV folds.

    Parameters
    ----------
    model : sklearn-compatible estimator or Pipeline
    X : Features
    y : Target
    task : regression or classification
    model_name : Model identifier
    cv_splits : Pre-generated CV splits (optional)
    """

    if cv_splits is None:
        cv_splits = get_cv_splits(
            X, y, task
        )

    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(
        cv_splits, start=1
    ):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        # Fresh model for each fold
        fold_model = clone(model)

        fold_model.fit(X_train, y_train)

        if task == "regression":

            predictions = fold_model.predict(
                X_valid
            )

            scores = regression_metrics(
                y_valid,
                predictions
            )

        elif task == "classification":

            probabilities = fold_model.predict_proba(
                X_valid
            )[:, 1]

            scores = classification_metrics(
                y_valid,
                probabilities
            )

        else:
            raise ValueError("Invalid task")

        scores["fold"] = fold
        fold_results.append(scores)

    results = pd.DataFrame(fold_results)

    summary = {}

    for column in results.columns:

        if column == "fold":
            continue

        summary[f"{column}_mean"] = (
            results[column].mean()
        )

        summary[f"{column}_std"] = (
            results[column].std()
        )

    summary["model_name"] = model_name
    summary["task"] = task

    return results, summary


def save_experiment(
    summary,
    filepath="reports/experiments.csv"
):
    """
    Append experiment summary to CSV.
    """

    import os

    os.makedirs(
        os.path.dirname(filepath),
        exist_ok=True
    )

    new_result = pd.DataFrame([summary])

    if os.path.exists(filepath):

        existing = pd.read_csv(filepath)

        updated = pd.concat(
            [existing, new_result],
            ignore_index=True
        )

    else:
        updated = new_result

    updated.to_csv(
        filepath,
        index=False
    )

    return updated
