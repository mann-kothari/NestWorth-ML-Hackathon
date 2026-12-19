
"""
NestWorth ML Hackathon
M3 - Regression Family
"""

import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
    BayesianRidge
)

from src.evaluation.comparison import (
    evaluate_cv,
    save_experiment
)

from src.evaluation.splitter import get_cv_splits


# ==========================================
# 1. Regression Model Registry
# ==========================================

def get_regression_models():

    return {
        "LinearRegression": LinearRegression(),

        "Ridge": Ridge(
            alpha=1.0
        ),

        "Lasso": Lasso(
            alpha=1.0,
            max_iter=10000
        ),

        "ElasticNet": ElasticNet(
            alpha=1.0,
            l1_ratio=0.5,
            max_iter=10000
        ),

        "HuberRegressor": HuberRegressor(
            epsilon=1.35,
            max_iter=2000
        ),

        "BayesianRidge": BayesianRidge()
    }


# ==========================================
# 2. Build Regression Pipeline
# ==========================================

def build_regression_pipeline(
    model,
    preprocessor
):

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", clone(model))
    ])


# ==========================================
# 3. Evaluate All Regression Models
# ==========================================

def evaluate_regression_models(
    X,
    y,
    preprocessor,
    save_results=True
):

    models = get_regression_models()

    cv_splits = get_cv_splits(
        X,
        y,
        task="regression"
    )

    summaries = []
    fold_results = {}

    for model_name, model in models.items():

        print(f"\nEvaluating: {model_name}")

        pipeline = build_regression_pipeline(
            model,
            preprocessor
        )

        results, summary = evaluate_cv(
            model=pipeline,
            X=X,
            y=y,
            task="regression",
            model_name=model_name,
            cv_splits=cv_splits
        )

        summaries.append(summary)

        fold_results[model_name] = results

        if save_results:

            save_experiment(
                summary,
                filepath="reports/m3_regression_experiments.csv"
            )

        print(
            f"Mean R2: {summary['r2_mean']:.4f}"
        )

        print(
            f"Mean RMSE: {summary['rmse_mean']:.4f}"
        )

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        by="r2_mean",
        ascending=False
    ).reset_index(drop=True)

    return leaderboard, fold_results
