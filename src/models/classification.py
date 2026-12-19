
"""
NestWorth - Classification Models

Baseline and ensemble classifiers for predicting sold_30d.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.base import clone

from sklearn.tree import DecisionTreeClassifier as DT


def get_classification_models():
    """Return sklearn-compatible classification models."""

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Bagging": BaggingClassifier(
            estimator=DT(
                max_depth=10,
                min_samples_leaf=2,
                random_state=42
            ),
            n_estimators=100,
            max_samples=0.8,
            random_state=42,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=42
        )
    }
