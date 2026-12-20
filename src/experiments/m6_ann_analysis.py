
"""
NestWorth M6 - Neural Network Experiments

ANN regression and classification with:
- Scaled numerical inputs
- Fold-safe preprocessing
- Early stopping
- Learning curves
- Holdout evaluation
- Saved Keras models
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
)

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
from src.models.ann import build_ann, get_callbacks


REPORT_PATH = Path(REPORT_DIR)
ARTIFACT_PATH = Path(ARTIFACT_DIR)

REPORT_PATH.mkdir(parents=True, exist_ok=True)
ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(RANDOM_STATE)


def load_data():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    return X, df[REGRESSION_TARGET], df[CLASSIFICATION_TARGET].astype(int)


def plot_learning_curve(history, task):
    plt.figure(figsize=(9, 5))

    plt.plot(
        history.history["loss"],
        label="Training loss"
    )
    plt.plot(
        history.history["val_loss"],
        label="Validation loss"
    )

    plt.title(f"ANN {task.title()} Learning Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = REPORT_PATH / f"m6_ann_{task}_learning_curve.png"
    plt.savefig(output, dpi=160)
    plt.close()

    print("Saved learning curve:", output)


def run_task(X, y, task):
    print("\n" + "=" * 65)
    print(f"M6 ANN - {task.upper()}")
    print("=" * 65)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y if task == "classification" else None,
    )

    # Keep early-stopping data separate from model fitting.
    X_fit, X_early, y_fit, y_early = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train if task == "classification" else None,
    )

    preprocessor = get_preprocessor("ann")

    X_fit_t = preprocessor.fit_transform(X_fit)
    X_early_t = preprocessor.transform(X_early)
    X_test_t = preprocessor.transform(X_test)

    target_scaler = None

    if task == "regression":
        target_scaler = StandardScaler()

        y_fit_t = target_scaler.fit_transform(
            np.asarray(y_fit).reshape(-1, 1)
        ).ravel()

        y_early_t = target_scaler.transform(
            np.asarray(y_early).reshape(-1, 1)
        ).ravel()

    else:
        y_fit_t = np.asarray(y_fit)
        y_early_t = np.asarray(y_early)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = build_ann(
        input_dim=X_fit_t.shape[1],
        task=task,
        hidden_units=(128, 64, 32),
        dropout_rate=0.20,
        learning_rate=0.0005,
        l2_strength=0.0001,
        batch_norm=True,
        seed=RANDOM_STATE,
    )

    history = model.fit(
        X_fit_t,
        y_fit_t,
        validation_data=(X_early_t, y_early_t),
        epochs=150,
        batch_size=32,
        callbacks=get_callbacks(
            task=task,
            patience=15,
        ),
        verbose=1,
    )

    plot_learning_curve(history, task)

    predictions = model.predict(
        X_test_t,
        verbose=0,
    ).ravel()

    if task == "regression":
        predictions = target_scaler.inverse_transform(
            predictions.reshape(-1, 1)
        ).ravel()

        metrics = {
            "r2": r2_score(y_test, predictions),
            "rmse": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),
            "mae": mean_absolute_error(y_test, predictions),
            "mape": mean_absolute_percentage_error(
                y_test, predictions
            ) * 100,
        }

    else:
        probabilities = predictions
        labels = (probabilities >= 0.5).astype(int)

        metrics = {
            "roc_auc": roc_auc_score(y_test, probabilities),
            "accuracy": accuracy_score(y_test, labels),
            "precision": precision_score(
                y_test, labels, zero_division=0
            ),
            "recall": recall_score(
                y_test, labels, zero_division=0
            ),
            "f1": f1_score(
                y_test, labels, zero_division=0
            ),
        }

    metrics.update({
        "task": task,
        "model": "ANN_Regularized",
        "epochs_trained": len(history.history["loss"]),
        "best_validation_loss": float(
            min(history.history["val_loss"])
        ),
        "training_rows": len(X_fit),
        "early_stopping_rows": len(X_early),
        "test_rows": len(X_test),
    })

    print("\nHoldout metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    model.save(
        ARTIFACT_PATH / f"m6_ann_{task}.keras"
    )

    joblib.dump(
        preprocessor,
        ARTIFACT_PATH / f"m6_ann_{task}_preprocessor.joblib",
    )

    if target_scaler is not None:
        joblib.dump(
            target_scaler,
            ARTIFACT_PATH / "m6_ann_regression_target_scaler.joblib",
        )

    pd.DataFrame([metrics]).to_csv(
        REPORT_PATH / f"m6_ann_{task}_metrics.csv",
        index=False,
    )

    return metrics


def build_comparison(ann_regression, ann_classification):
    """Place ANN holdout results beside existing CV benchmarks.

    The evaluation protocols differ, so the table is descriptive,
    not a controlled ranking.
    """

    rows = [
        {
            "task": "regression",
            "model": "ANN_Regularized",
            "metric": "R2",
            "score": ann_regression["r2"],
            "evaluation": "M6 holdout",
        },
        {
            "task": "classification",
            "model": "ANN_Regularized",
            "metric": "ROC-AUC",
            "score": ann_classification["roc_auc"],
            "evaluation": "M6 holdout",
        },
    ]

    regression_file = REPORT_PATH / "unified_regression_leaderboard.csv"
    if regression_file.exists():
        old = pd.read_csv(regression_file)

        for _, row in old.iterrows():
            rows.append({
                "task": "regression",
                "model": row["model_name"],
                "metric": "R2",
                "score": row["r2_mean"],
                "evaluation": "Previous 5-fold CV",
            })

    classification_file = REPORT_PATH / "final_classification_leaderboard.csv"
    if classification_file.exists():
        old = pd.read_csv(classification_file)

        for _, row in old.iterrows():
            rows.append({
                "task": "classification",
                "model": row["model_name"],
                "metric": "ROC-AUC",
                "score": row["roc_auc_mean"],
                "evaluation": "Previous 5-fold CV",
            })

    pd.DataFrame(rows).to_csv(
        REPORT_PATH / "m6_ann_tree_comparison.csv",
        index=False,
    )


def main():
    X, y_reg, y_clf = load_data()

    print("Dataset:", X.shape)
    print("TensorFlow:", tf.__version__)

    regression_metrics = run_task(
        X, y_reg, "regression"
    )

    classification_metrics_result = run_task(
        X, y_clf, "classification"
    )

    pd.DataFrame([
        regression_metrics,
        classification_metrics_result,
    ]).to_csv(
        REPORT_PATH / "m6_ann_summary.csv",
        index=False,
    )

    build_comparison(
        regression_metrics,
        classification_metrics_result,
    )

    print("\nM6 ANN experiments completed.")
    print("Reports:", REPORT_PATH.resolve())
    print("Artifacts:", ARTIFACT_PATH.resolve())


if __name__ == "__main__":
    main()
