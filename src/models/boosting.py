
"""
NestWorth - Boosting Models

AdaBoost and XGBoost estimators for:
1. House price regression
2. 30-day sale classification

Early stopping is configured separately during holdout training.
"""

from sklearn.ensemble import (
    AdaBoostRegressor,
    AdaBoostClassifier,
)
from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier,
)

from xgboost import (
    XGBRegressor,
    XGBClassifier,
)

from src.config import RANDOM_STATE


def get_regression_boosting_models():
    """Return boosting estimators for price prediction."""

    return {
        "AdaBoost": AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=4,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
            ),
            n_estimators=100,
            learning_rate=0.05,
            loss="linear",
            random_state=RANDOM_STATE,
        ),

        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="rmse",
            verbosity=0,
        ),
    }


def get_classification_boosting_models():
    """Return boosting estimators for sale prediction."""

    return {
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
            ),
            n_estimators=100,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),

        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="auc",
            verbosity=0,
        ),
    }
