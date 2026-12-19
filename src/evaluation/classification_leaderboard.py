
"""
NestWorth - Unified Classification Leaderboard

Compares classification models using identical
5-fold Stratified Cross-Validation.
"""

import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from src.config import (
    TRAIN_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    REPORT_DIR,
)

from src.evaluation.comparison import evaluate_cv
from src.evaluation.splitter import get_cv_splits

from src.models.classification import get_classification_models
from src.features.preprocessing import get_preprocessor


def load_classification_data():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = df[CLASSIFICATION_TARGET]

    return X, y


def build_classification_registry():
    registry = {}

    models = get_classification_models()

    for name, model in models.items():

        model_type = (
            "linear"
            if name == "LogisticRegression"
            else "tree"
        )

        registry[name] = Pipeline([
            ("preprocessor", get_preprocessor(model_type)),
            ("model", clone(model)),
        ])

    return registry


def run_classification_leaderboard():

    print("=" * 70)
    print("NESTWORTH - CLASSIFICATION LEADERBOARD")
    print("=" * 70)

    X, y = load_classification_data()

    print("Training features:", X.shape)
    print("Classification target:", y.shape)
    print("Positive class ratio:", round(y.mean(), 4))

    cv_splits = get_cv_splits(
        X,
        y,
        task="classification"
    )

    print("CV folds:", len(cv_splits))

    models = build_classification_registry()

    summaries = []
    fold_results = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("Evaluating:", name)

        folds, summary = evaluate_cv(
            model=model,
            X=X,
            y=y,
            task="classification",
            model_name=name,
            cv_splits=cv_splits,
        )

        summaries.append(summary)
        fold_results[name] = folds

        print(f"Mean ROC-AUC: {summary['roc_auc_mean']:.5f}")
        print(f"Mean Accuracy: {summary['accuracy_mean']:.5f}")
        print(f"Mean Precision: {summary['precision_mean']:.5f}")
        print(f"Mean Recall: {summary['recall_mean']:.5f}")
        print(f"Mean F1: {summary['f1_mean']:.5f}")

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        by=["roc_auc_mean", "f1_mean"],
        ascending=[False, False],
    ).reset_index(drop=True)

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    leaderboard.to_csv(
        report_dir / "unified_classification_leaderboard.csv",
        index=False,
    )

    for name, folds in fold_results.items():

        safe_name = name.lower().replace(" ", "_")

        folds.to_csv(
            report_dir / f"classification_{safe_name}_folds.csv",
            index=False,
        )

    print("\n" + "=" * 70)
    print("FINAL CLASSIFICATION LEADERBOARD")
    print("=" * 70)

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

    print("\nSaved: reports/unified_classification_leaderboard.csv")

    return leaderboard


if __name__ == "__main__":
    run_classification_leaderboard()
