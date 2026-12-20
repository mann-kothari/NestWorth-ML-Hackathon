"""
NestWorth - M4 Tree Tuning, OOB Analysis and Feature Importance

Tasks:
1. Tune Decision Tree depth for regression and classification.
2. Evaluate Bagging and Random Forest with OOB scoring.
3. Generate Decision Tree visualizations.
4. Calculate permutation feature importance for both targets.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.pipeline import Pipeline
from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier,
    plot_tree,
)
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    BaggingRegressor,
    BaggingClassifier,
)
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, roc_auc_score

from src.config import (
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
)
from src.features.preprocessing import get_preprocessor
from src.evaluation.splitter import (
    get_regression_cv,
    get_classification_cv,
    get_holdout_split,
)
from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

REPORTS = Path("reports")
ARTIFACTS = Path("artifacts")

REPORTS.mkdir(exist_ok=True)
ARTIFACTS.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv("data/raw/nestworth_train.csv")

X = df.drop(columns=[
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
])

y_reg = df[REGRESSION_TARGET]
y_cls = df[CLASSIFICATION_TARGET]

print("Dataset:", X.shape)


# --------------------------------------------------
# 1. DECISION TREE DEPTH TUNING
# --------------------------------------------------

def tune_decision_tree(X, y, task):

    print(f"\nTuning Decision Tree: {task}")

    if task == "regression":
        estimator = DecisionTreeRegressor(
            random_state=RANDOM_STATE
        )
        cv = get_regression_cv()
        scoring = "r2"

    else:
        estimator = DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
        cv = get_classification_cv()
        scoring = "roc_auc"

    pipeline = Pipeline([
        ("preprocessor", get_preprocessor("tree")),
        ("model", estimator),
    ])

    params = {
        "model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [2, 5, 10],
    }

    search = GridSearchCV(
        pipeline,
        params,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X, y)

    print("Best parameters:", search.best_params_)
    print("Best CV score:", search.best_score_)

    # Save best pipeline
    joblib.dump(
        search.best_estimator_,
        ARTIFACTS / f"m4_best_decision_tree_{task}.joblib",
    )

    # Save tuning results
    results = pd.DataFrame(search.cv_results_)

    results.to_csv(
        REPORTS / f"m4_decision_tree_tuning_{task}.csv",
        index=False,
    )

    return search.best_estimator_


# --------------------------------------------------
# 2. DECISION TREE VISUALIZATION
# --------------------------------------------------

def save_tree_plot(model, task):

    preprocessor = model.named_steps["preprocessor"]
    tree_model = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    plt.figure(figsize=(24, 12))

    plot_tree(
        tree_model,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=7,
    )

    plt.title(
        f"NestWorth - Decision Tree ({task.title()})"
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS / f"m4_decision_tree_{task}.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()


# --------------------------------------------------
# 3. BAGGING AND RANDOM FOREST OOB
# --------------------------------------------------

def evaluate_oob(X, y, task):

    print(f"\nOOB evaluation: {task}")

    if task == "regression":
        models = {
            "Bagging": BaggingRegressor(
                n_estimators=300,
                max_samples=0.8,
                bootstrap=True,
                oob_score=True,
                estimator=DecisionTreeRegressor(
                    max_depth=24,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                ),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),

            "RandomForest": RandomForestRegressor(
                n_estimators=300,
                max_depth=24,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.9,
                bootstrap=True,
                oob_score=True,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        }

    else:
        models = {
            "Bagging": BaggingClassifier(
                n_estimators=300,
                max_samples=0.8,
                bootstrap=True,
                oob_score=True,
                estimator=DecisionTreeClassifier(
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                ),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),

            "RandomForest": RandomForestClassifier(
                n_estimators=300,
                max_depth=24,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features="sqrt",
                bootstrap=True,
                oob_score=True,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        }

    results = []

    for name, estimator in models.items():

        print(f"Fitting {name}...")

        pipeline = Pipeline([
            ("preprocessor", get_preprocessor("tree")),
            ("model", estimator),
        ])

        pipeline.fit(X, y)

        fitted_model = pipeline.named_steps["model"]

        oob_score = fitted_model.oob_score_

        if task == "regression":
            oob_predictions = fitted_model.oob_prediction_

            valid = np.isfinite(oob_predictions)

            metrics = regression_metrics(
                y.iloc[valid],
                oob_predictions[valid],
            )

            row = {
                "task": task,
                "model": name,
                "oob_score": oob_score,
                "oob_r2": metrics["r2"],
                "oob_rmse": metrics["rmse"],
                "oob_mae": metrics["mae"],
                "oob_mape": metrics["mape"],
            }

        else:
            oob_probabilities = fitted_model.oob_decision_function_

            valid = np.isfinite(oob_probabilities).all(axis=1)

            probabilities = oob_probabilities[valid, 1]

            metrics = classification_metrics(
                y.iloc[valid],
                probabilities,
            )

            row = {
                "task": task,
                "model": name,
                "oob_score": oob_score,
                "oob_roc_auc": metrics["roc_auc"],
                "oob_accuracy": metrics["accuracy"],
                "oob_precision": metrics["precision"],
                "oob_recall": metrics["recall"],
                "oob_f1": metrics["f1"],
            }

        results.append(row)

        joblib.dump(
            pipeline,
            ARTIFACTS / f"m4_oob_{name.lower()}_{task}.joblib",
        )

        print(row)

    return results


# --------------------------------------------------
# 4. PERMUTATION FEATURE IMPORTANCE
# --------------------------------------------------

def calculate_importance(X, y, task, model):

    print(f"\nFeature importance: {task}")

    X_train, X_val, y_train, y_val = get_holdout_split(
        X,
        y,
        task=task,
    )

    # Refit pipeline only on training portion
    model.fit(X_train, y_train)

    scoring = "r2" if task == "regression" else "roc_auc"

    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring=scoring,
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    results = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values(
        "importance_mean",
        ascending=False,
    )

    results.to_csv(
        REPORTS / f"m4_{task}_feature_importance.csv",
        index=False,
    )

    plot_data = results.sort_values("importance_mean")

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        capsize=3,
    )

    plt.axvline(0, linewidth=0.8)
    plt.xlabel(f"Decrease in validation {scoring}")
    plt.title(f"NestWorth - {task.title()} Feature Importance")

    plt.tight_layout()

    plt.savefig(
        REPORTS / f"m4_{task}_feature_importance.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()

    print(results.head(10).to_string(index=False))


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    # Decision Tree tuning
    regression_tree = tune_decision_tree(
        X, y_reg, "regression"
    )

    classification_tree = tune_decision_tree(
        X, y_cls, "classification"
    )

    # Decision Tree plots
    save_tree_plot(regression_tree, "regression")
    save_tree_plot(classification_tree, "classification")

    # OOB experiments
    oob_results = []

    oob_results.extend(
        evaluate_oob(X, y_reg, "regression")
    )

    oob_results.extend(
        evaluate_oob(X, y_cls, "classification")
    )

    pd.DataFrame(oob_results).to_csv(
        REPORTS / "m4_oob_results.csv",
        index=False,
    )

    # Feature importance using Random Forest
    regression_rf = Pipeline([
        ("preprocessor", get_preprocessor("tree")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=24,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    classification_rf = Pipeline([
        ("preprocessor", get_preprocessor("tree")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=24,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    calculate_importance(
        X, y_reg, "regression", regression_rf
    )

    calculate_importance(
        X, y_cls, "classification", classification_rf
    )

    print("\nM4 tree and OOB analysis completed.")


if __name__ == "__main__":
    main()