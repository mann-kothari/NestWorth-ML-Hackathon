
import numpy as np

from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    train_test_split
)

from src.config import (
    RANDOM_STATE,
    N_SPLITS,
    VALIDATION_SIZE
)


def get_regression_cv():
    """
    Return common CV strategy for regression.
    """
    return KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def get_classification_cv():
    """
    Return common CV strategy for classification.
    """
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def get_holdout_split(X, y, task="regression"):
    """
    Generate a common 80:20 holdout split.

    Classification uses stratification.
    """

    stratify = y if task == "classification" else None

    return train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify
    )


def get_cv_splits(X, y, task="regression"):
    """
    Materialize CV splits for reproducible
    model-to-model comparisons.
    """

    if task == "regression":
        cv = get_regression_cv()

    elif task == "classification":
        cv = get_classification_cv()

    else:
        raise ValueError("Unknown task")

    return list(cv.split(X, y))
