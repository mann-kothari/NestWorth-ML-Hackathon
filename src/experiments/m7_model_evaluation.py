
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from xgboost import XGBRegressor, XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import (
    TRAIN_PATH,
    ID_COLUMN,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
)
from src.features.preprocessing import get_preprocessor


REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
REPORTS.mkdir(exist_ok=True)
ARTIFACTS.mkdir(exist_ok=True)


def load_data():
    df = pd.read_csv(ROOT / TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    return (
        X,
        df[REGRESSION_TARGET],
        df[CLASSIFICATION_TARGET].astype(int),
    )


def build_regressor():
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=350,
        max_depth=4,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="rmse",
        verbosity=0,
    )


def build_classifier():
    return XGBClassifier(
        objective="binary:logistic",
        n_estimators=350,
        max_depth=2,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="auc",
        verbosity=0,
    )


def evaluate_regression(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    preprocessor = get_preprocessor("tree")
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    model = build_regressor()
    model.fit(X_train_t, y_train)

    predictions = model.predict(X_test_t)
    residuals = np.asarray(y_test) - predictions

    metrics = {
        "task": "regression",
        "model": "XGBoost",
        "r2": r2_score(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "mae": mean_absolute_error(y_test, predictions),
        "mape": mean_absolute_percentage_error(
            y_test, predictions
        ) * 100,
        "test_rows": len(y_test),
    }

    pd.DataFrame([metrics]).to_csv(
        REPORTS / "m7_regression_holdout_metrics.csv",
        index=False,
    )

    plt.figure(figsize=(8, 6))
    plt.scatter(predictions, residuals, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted price (lakh)")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("M7 XGBoost Regression Residual Plot")
    plt.tight_layout()
    plt.savefig(REPORTS / "m7_regression_residuals.png", dpi=150)
    plt.close()

    joblib.dump(
        {"preprocessor": preprocessor, "model": model},
        ARTIFACTS / "m7_final_regression_model.joblib",
    )

    return metrics


def evaluate_classification(X, y):
    # 70% fit, 10% threshold validation, 20% final test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp,
        test_size=2/3,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    preprocessor = get_preprocessor("tree")
    X_train_t = preprocessor.fit_transform(X_train)
    X_valid_t = preprocessor.transform(X_valid)
    X_test_t = preprocessor.transform(X_test)

    model = build_classifier()
    model.fit(X_train_t, y_train)

    valid_probs = model.predict_proba(X_valid_t)[:, 1]

    thresholds = np.arange(0.20, 0.81, 0.01)
    threshold_rows = []

    for threshold in thresholds:
        preds = (valid_probs >= threshold).astype(int)
        threshold_rows.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_valid, preds),
            "precision": precision_score(
                y_valid, preds, zero_division=0
            ),
            "recall": recall_score(
                y_valid, preds, zero_division=0
            ),
            "f1": f1_score(
                y_valid, preds, zero_division=0
            ),
        })

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(
        REPORTS / "m7_threshold_analysis.csv",
        index=False,
    )

    # Select the threshold on validation data only.
    best_row = threshold_df.sort_values(
        ["f1", "threshold"],
        ascending=[False, False],
    ).iloc[0]

    best_threshold = float(best_row["threshold"])

    test_probs = model.predict_proba(X_test_t)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    metrics = {
        "task": "classification",
        "model": "XGBoost",
        "threshold": best_threshold,
        "roc_auc": roc_auc_score(y_test, test_probs),
        "accuracy": accuracy_score(y_test, test_preds),
        "validation_f1": float(best_row["f1"]),
        "validation_precision": float(best_row["precision"]),
        "validation_recall": float(best_row["recall"]),
        "validation_accuracy": float(best_row["accuracy"]),
        "precision": precision_score(
            y_test, test_preds, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_preds, zero_division=0
        ),
        "f1": f1_score(
            y_test, test_preds, zero_division=0
        ),
        "test_rows": len(y_test),
    }

    pd.DataFrame([metrics]).to_csv(
        REPORTS / "m7_classification_holdout_metrics.csv",
        index=False,
    )

    cm = confusion_matrix(y_test, test_preds)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not sold", "Sold"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(
        f"M7 XGBoost Confusion Matrix (threshold={best_threshold:.2f})"
    )
    plt.tight_layout()
    plt.savefig(REPORTS / "m7_confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        threshold_df["threshold"],
        threshold_df["f1"],
        label="F1",
    )
    plt.plot(
        threshold_df["threshold"],
        threshold_df["precision"],
        label="Precision",
    )
    plt.plot(
        threshold_df["threshold"],
        threshold_df["recall"],
        label="Recall",
    )
    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected threshold: {best_threshold:.2f}",
    )
    plt.xlabel("Classification threshold")
    plt.ylabel("Score")
    plt.title("M7 Classification Threshold Analysis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "m7_threshold_analysis.png", dpi=150)
    plt.close()

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model,
            "threshold": best_threshold,
        },
        ARTIFACTS / "m7_final_classification_model.joblib",
    )

    return metrics



def build_unified_comparison():
    comparison_columns = [
        "task", "model", "metric",
        "score_mean", "score_std", "evaluation",
        "r2", "rmse", "mae", "mape",
        "roc_auc", "accuracy", "precision", "recall", "f1",
        "threshold", "test_rows",
    ]

    # Previous M3/M4 five-fold CV leaderboards
    reg = pd.read_csv(
        REPORTS / "unified_regression_leaderboard.csv"
    )
    clf = pd.read_csv(
        REPORTS / "final_classification_leaderboard.csv"
    )

    reg["evaluation"] = "Previous 5-fold CV"
    clf["evaluation"] = "Previous 5-fold CV"

    reg["metric"] = "R2"
    clf["metric"] = "ROC-AUC"

    reg["score_mean"] = reg["r2_mean"]
    reg["score_std"] = reg["r2_std"]
    clf["score_mean"] = clf["roc_auc_mean"]
    clf["score_std"] = clf["roc_auc_std"]

    reg_rows = reg[[
        "task", "model_name", "metric",
        "score_mean", "score_std", "evaluation",
    ]].rename(columns={"model_name": "model"})

    clf_rows = clf[[
        "task", "model_name", "metric",
        "score_mean", "score_std", "evaluation",
    ]].rename(columns={"model_name": "model"})

    # M5 tuned five-fold CV results
    m5_reg = pd.read_csv(
        REPORTS / "m5_regression_cv_summary.csv"
    )
    m5_clf = pd.read_csv(
        REPORTS / "m5_classification_cv_summary.csv"
    )

    for df, task, metric in [
        (m5_reg, "regression", "R2"),
        (m5_clf, "classification", "ROC-AUC"),
    ]:
        df["task"] = task
        df["metric"] = metric
        df["score_mean"] = df["cv_score_mean"]
        df["score_std"] = df["cv_score_std"]
        df["evaluation"] = "M5 tuned 5-fold CV"

    m5_rows = pd.concat([
        m5_reg[[
            "task", "model", "metric",
            "score_mean", "score_std", "evaluation",
        ]],
        m5_clf[[
            "task", "model", "metric",
            "score_mean", "score_std", "evaluation",
        ]],
    ], ignore_index=True)

    # Helper: convert a holdout metrics CSV into comparison rows.
    def make_holdout_rows(df, task, model_col="model"):
        rows = []

        for _, source in df.iterrows():
            row = {
                "task": task,
                "model": source[model_col],
                "metric": "R2" if task == "regression" else "ROC-AUC",
                "score_mean": (
                    source["r2"] if task == "regression"
                    else source["roc_auc"]
                ),
                "score_std": float("nan"),
                "evaluation": "Holdout",
            }

            for column in comparison_columns:
                if column in source.index and column not in row:
                    row[column] = source[column]

            rows.append(row)

        return pd.DataFrame(rows)

    # M6 ANN holdout results
    m6 = pd.read_csv(REPORTS / "m6_ann_summary.csv")
    m6_reg = make_holdout_rows(
        m6[m6["task"] == "regression"], "regression"
    )
    m6_clf = make_holdout_rows(
        m6[m6["task"] == "classification"], "classification"
    )

    # M7 XGBoost holdout results
    m7_reg = make_holdout_rows(
        pd.read_csv(
            REPORTS / "m7_regression_holdout_metrics.csv"
        ),
        "regression",
    )
    m7_clf = make_holdout_rows(
        pd.read_csv(
            REPORTS / "m7_classification_holdout_metrics.csv"
        ),
        "classification",
    )

    comparison = pd.concat(
        [
            reg_rows, clf_rows, m5_rows,
            m6_reg, m6_clf, m7_reg, m7_clf,
        ],
        ignore_index=True,
    )

    # Ensure every row has the same columns.
    comparison = comparison.reindex(
        columns=comparison_columns
    )

    comparison.to_csv(
        REPORTS / "m7_unified_model_comparison.csv",
        index=False,
    )



def write_selection_report(reg_metrics, clf_metrics):
    content = f"""# M7 Final Model Evaluation and Selection

## Evaluation protocol

- Regression: independent 20% holdout.
- Classification: 70% training, 10% threshold validation,
  and 20% untouched test.
- Classification threshold selected by validation F1.
- Previous five-fold CV scores are reported separately.

## Selected regression model: XGBoost

- R2: {reg_metrics['r2']:.4f}
- RMSE: {reg_metrics['rmse']:.4f}
- MAE: {reg_metrics['mae']:.4f}
- MAPE: {reg_metrics['mape']:.2f}%

## Selected classification model: XGBoost

- Threshold: {clf_metrics['threshold']:.2f}
- Validation F1: {clf_metrics['validation_f1']:.4f}
- Validation precision: {clf_metrics['validation_precision']:.4f}
- Validation recall: {clf_metrics['validation_recall']:.4f}
- Validation accuracy: {clf_metrics['validation_accuracy']:.4f}
- ROC-AUC: {clf_metrics['roc_auc']:.4f}
- Accuracy: {clf_metrics['accuracy']:.4f}
- Precision: {clf_metrics['precision']:.4f}
- Recall: {clf_metrics['recall']:.4f}
- F1: {clf_metrics['f1']:.4f}

## Selection rationale

M5 tuned XGBoost recorded the strongest available five-fold
CV score for both regression and classification.

The M7 holdout metrics provide a separate evaluation of
freshly trained XGBoost models. They must not be directly
mixed with earlier cross-validation scores.

Classification threshold was selected using validation data,
not the final test set.

See the M7 comparison CSV, confusion matrix, threshold analysis,
and regression residual plot for supporting evidence.
"""

    (REPORTS / "m7_final_model_selection.md").write_text(
        content,
        encoding="utf-8",
    )


def main():
    X, y_reg, y_clf = load_data()

    print("Dataset:", X.shape)

    reg_metrics = evaluate_regression(X, y_reg)
    print("\nRegression holdout:", reg_metrics)

    clf_metrics = evaluate_classification(X, y_clf)
    print("\nClassification holdout:", clf_metrics)

    build_unified_comparison()
    write_selection_report(reg_metrics, clf_metrics)

    print("\nM7 evaluation completed.")
    print("Reports:", REPORTS.resolve())
    print("Artifacts:", ARTIFACTS.resolve())


if __name__ == "__main__":
    main()
