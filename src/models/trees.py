
"""
NestWorth - Tree and Bagging Regression Models
Owner: M4 - ML Engineer
"""

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    BaggingRegressor,
)

from src.config import RANDOM_STATE


def get_tree_models():
    """
    Return baseline tree-based regression models.
    """

    models = {
        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Bagging": BaggingRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=None,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
            ),
            n_estimators=100,
            max_samples=0.8,
            max_features=1.0,
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    return models
