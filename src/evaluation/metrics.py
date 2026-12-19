
import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def regression_metrics(y_true, y_pred):

    return {
        "r2": r2_score(y_true, y_pred),

        "rmse": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "mae": mean_absolute_error(
            y_true, y_pred
        ),

        "mape": mean_absolute_percentage_error(
            y_true, y_pred
        ) * 100
    }


def classification_metrics(
    y_true,
    y_proba,
    threshold=0.50
):

    y_pred = (
        np.asarray(y_proba) >= threshold
    ).astype(int)

    return {
        "roc_auc": roc_auc_score(
            y_true, y_proba
        ),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        )
    }


def leaderboard_score(r2, roc_auc):

    gini = 2 * roc_auc - 1

    # Negative contributions count as zero
    regression_component = max(0, r2)
    classification_component = max(0, gini)

    score = (
        50 * regression_component
        + 50 * classification_component
    )

    return {
        "r2": r2,
        "roc_auc": roc_auc,
        "gini": gini,
        "leaderboard_score": score
    }
