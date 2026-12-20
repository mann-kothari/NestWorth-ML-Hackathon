
"""
NestWorth - M5 Boosting Analysis

Evaluates AdaBoost and XGBoost for regression and classification.
Uses shared 5-fold CV, hyperparameter tuning, separate XGBoost
early-stopping holdout experiments, and feature importance.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor, XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    TRAIN_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
    REPORT_DIR,
    ARTIFACT_DIR,
)
from src.features.preprocessing import get_preprocessor
from src.evaluation.splitter import (
    get_cv_splits,
    get_holdout_split,
)
from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics,
)
from src.models.boosting import (
    get_regression_boosting_models,
    get_classification_boosting_models,
)

from sklearn.metrics import make_scorer


REPORT_PATH = Path(REPORT_DIR)
ARTIFACT_PATH = Path(ARTIFACT_DIR)

REPORT_PATH.mkdir(parents=True, exist_ok=True)
ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y_reg = df[REGRESSION_TARGET]
    y_clf = df[CLASSIFICATION_TARGET].astype(int)

    return X, y_reg, y_clf


def regression_rmse_scorer(y_true, y_pred):
    from sklearn.metrics import root_mean_squared_error
    return -root_mean_squared_error(y_true, y_pred)


def get_search_grids(task):
    if task == "regression":
        return {
            "AdaBoost": {
                "model__n_estimators": [75, 150],
                "model__learning_rate": [0.03, 0.1],
                "model__estimator__max_depth": [2, 4],
            },
            "XGBoost": {
                "model__n_estimators": [200, 350],
                "model__max_depth": [2, 4],
                "model__learning_rate": [0.03, 0.07],
            },
        }

    return {
        "AdaBoost": {
            "model__n_estimators": [75, 150],
            "model__learning_rate": [0.03, 0.1],
            "model__estimator__max_depth": [1, 2],
        },
        "XGBoost": {
            "model__n_estimators": [200, 350],
            "model__max_depth": [2, 4],
            "model__learning_rate": [0.03, 0.07],
        },
    }


def evaluate_cv_models(X, y, task, models):
    print(f"\n{'=' * 65}")
    print(f"M5 {task.upper()} - FIVE-FOLD CROSS VALIDATION")
    print(f"{'=' * 65}")

    cv_splits = get_cv_splits(X, y, task=task)
    scoring = "r2" if task == "regression" else "roc_auc"

    fold_rows = []
    summary_rows = []
    best_estimators = {}

    grids = get_search_grids(task)

    for name, estimator in models.items():
        print(f"\nTuning {name}...")

        pipeline = Pipeline([
            ("preprocessor", get_preprocessor("tree")),
            ("model", clone(estimator)),
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grids[name],
            scoring=scoring,
            cv=cv_splits,
            n_jobs=-1,
            refit=True,
            verbose=1,
            return_train_score=False,
        )

        search.fit(X, y)
        best_estimators[name] = search.best_estimator_

        print("Best parameters:", search.best_params_)
        print("Best CV score:", round(search.best_score_, 6))

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.to_csv(
            REPORT_PATH / f"m5_{task}_{name.lower()}_tuning.csv",
            index=False,
        )

        best_index = search.best_index_
        fold_scores = [
            search.cv_results_[f"split{i}_test_score"][best_index]
            for i in range(len(cv_splits))
        ]

        for fold_number, score in enumerate(fold_scores, start=1):
            fold_rows.append({
                "task": task,
                "model": name,
                "fold": fold_number,
                "score": score,
            })

        summary_rows.append({
            "task": task,
            "model": name,
            "cv_score_mean": np.mean(fold_scores),
            "cv_score_std": np.std(fold_scores),
            "best_params": str(search.best_params_),
        })

    pd.DataFrame(fold_rows).to_csv(
        REPORT_PATH / f"m5_{task}_fold_results.csv",
        index=False,
    )

    pd.DataFrame(summary_rows).to_csv(
        REPORT_PATH / f"m5_{task}_cv_summary.csv",
        index=False,
    )

    return best_estimators


def run_early_stopping(X, y, task, best_estimators):
    """Train tuned XGBoost on a separate holdout split."""

    print(f"\n{'=' * 65}")
    print(f"M5 {task.upper()} - XGBOOST EARLY STOPPING")
    print(f"{'=' * 65}")

    X_train, X_valid, y_train, y_valid = get_holdout_split(
        X, y, task=task
    )

    preprocessor = get_preprocessor("tree")
    X_train_t = preprocessor.fit_transform(X_train)
    X_valid_t = preprocessor.transform(X_valid)

    xgb_pipeline = best_estimators["XGBoost"]
    best_model = xgb_pipeline.named_steps["model"]

    params = best_model.get_params()
    params["n_estimators"] = 1000
    params["early_stopping_rounds"] = 30
    params["verbosity"] = 0

    if task == "regression":
        model = XGBRegressor(**params)
        model.fit(
            X_train_t,
            y_train,
            eval_set=[(X_valid_t, y_valid)],
            verbose=False,
        )

        predictions = model.predict(X_valid_t)
        metrics = regression_metrics(y_valid, predictions)

    else:
        model = XGBClassifier(**params)
        model.fit(
            X_train_t,
            y_train,
            eval_set=[(X_valid_t, y_valid)],
            verbose=False,
        )

        probabilities = model.predict_proba(X_valid_t)[:, 1]
        metrics = classification_metrics(y_valid, probabilities)

    metrics.update({
        "task": task,
        "model": "XGBoost_EarlyStopping",
        "best_iteration": int(model.best_iteration),
        "validation_rows": len(X_valid),
    })

    pd.DataFrame([metrics]).to_csv(
        REPORT_PATH / f"m5_{task}_early_stopping.csv",
        index=False,
    )

    # Save the fitted preprocessing + early-stopped model.
    import joblib

    fitted_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    joblib.dump(
        fitted_pipeline,
        ARTIFACT_PATH / f"m5_xgboost_{task}_early_stopping.joblib",
    )

    # Feature importance from the fitted XGBoost model.
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        REPORT_PATH / f"m5_{task}_xgboost_feature_importance.csv",
        index=False,
    )

    print("Early stopping best iteration:", model.best_iteration)
    print("Holdout metrics:", metrics)

    return metrics


def run():
    X, y_reg, y_clf = load_data()

    print("Training feature shape:", X.shape)

    regression_models = get_regression_boosting_models()
    classification_models = get_classification_boosting_models()

    reg_best = evaluate_cv_models(
        X, y_reg, "regression", regression_models
    )

    clf_best = evaluate_cv_models(
        X, y_clf, "classification", classification_models
    )

    reg_early = run_early_stopping(
        X, y_reg, "regression", reg_best
    )

    clf_early = run_early_stopping(
        X, y_clf, "classification", clf_best
    )

    pd.DataFrame([reg_early, clf_early]).to_csv(
        REPORT_PATH / "m5_early_stopping_summary.csv",
        index=False,
    )

    print("\nM5 boosting analysis completed.")
    print("Reports saved in:", REPORT_PATH.resolve())
    print("Models saved in:", ARTIFACT_PATH.resolve())


if __name__ == "__main__":
    run()
