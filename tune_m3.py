
"""
NestWorth ML Hackathon
M3 - Regression Hyperparameter Tuning
"""

import time
import json
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from src.config import REPORT_DIR

from src.evaluation.splitter import get_cv_splits

from src.features.m3_preprocessing import (
    load_regression_data,
    get_m3_preprocessor
)

from src.features.m3_features import (
    M3FeatureEngineer
)

from src.models.regression import (
    get_regression_models
)


# ==========================================
# 1. Hyperparameter Search Spaces
# ==========================================

PARAM_GRIDS = {

    "Ridge": {
        "model__alpha": [
            0.001, 0.01, 0.1, 0.5,
            1.0, 5.0, 10.0, 50.0, 100.0
        ]
    },

    "Lasso": {
        "model__alpha": [
            0.001, 0.005, 0.01, 0.05,
            0.1, 0.25, 0.5, 1.0
        ]
    },

    "ElasticNet": {
        "model__alpha": [
            0.001, 0.005, 0.01, 0.05,
            0.1, 0.25, 0.5, 1.0
        ],

        "model__l1_ratio": [
            0.1, 0.25, 0.5, 0.75, 0.9
        ]
    },

    "HuberRegressor": {
        "model__epsilon": [
            1.1, 1.2, 1.35,
            1.5, 1.75, 2.0
        ],

        "model__alpha": [
            0.0001, 0.001,
            0.01, 0.1, 1.0
        ]
    },

    "BayesianRidge": {
        "model__alpha_1": [1e-6, 1e-4],
        "model__alpha_2": [1e-6, 1e-4],
        "model__lambda_1": [1e-6, 1e-4],
        "model__lambda_2": [1e-6, 1e-4]
    }
}


# ==========================================
# 2. Main Tuning Function
# ==========================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("M3 - REGRESSION HYPERPARAMETER TUNING")
    print("=" * 70)

    X, y = load_regression_data()

    X_engineered = (
        M3FeatureEngineer().fit_transform(X)
    )

    cv_splits = get_cv_splits(
        X,
        y,
        task="regression"
    )

    models = get_regression_models()

    report_dir = Path(REPORT_DIR)

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    tuning_results = []
    best_parameters = {}

    # ======================================
    # 3. Tune Each Model
    # ======================================

    for model_name, param_grid in PARAM_GRIDS.items():

        print("\n" + "=" * 70)
        print("Tuning:", model_name)
        print("=" * 70)

        pipeline = Pipeline([
            (
                "feature_engineering",
                M3FeatureEngineer()
            ),
            (
                "preprocessor",
                get_m3_preprocessor(X_engineered)
            ),
            (
                "model",
                models[model_name]
            )
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "mape": "neg_mean_absolute_percentage_error"
            },
            refit="r2",
            cv=cv_splits,
            n_jobs=1,
            verbose=1,
            return_train_score=True,
            error_score="raise"
        )

        search.fit(X, y)

        best_index = search.best_index_

        result = {
            "model_name": model_name,

            "r2_mean":
                search.best_score_,

            "r2_std":
                search.cv_results_[
                    "std_test_r2"
                ][best_index],

            "rmse_mean":
                -search.cv_results_[
                    "mean_test_rmse"
                ][best_index],

            "mae_mean":
                -search.cv_results_[
                    "mean_test_mae"
                ][best_index],

            "mape_mean":
                -100 * search.cv_results_[
                    "mean_test_mape"
                ][best_index],

            "train_r2":
                search.cv_results_[
                    "mean_train_r2"
                ][best_index]
        }

        tuning_results.append(result)

        best_parameters[model_name] = (
            search.best_params_
        )

        print("\nBest parameters:")
        print(search.best_params_)

        print(
            f"Best CV R2: "
            f"{search.best_score_:.6f}"
        )

        pd.DataFrame(
            search.cv_results_
        ).to_csv(
            report_dir /
            f"m3_tuning_{model_name}.csv",
            index=False
        )

    # ======================================
    # 4. Final Tuning Leaderboard
    # ======================================

    leaderboard = pd.DataFrame(
        tuning_results
    )

    leaderboard = leaderboard.sort_values(
        "r2_mean",
        ascending=False
    ).reset_index(drop=True)

    leaderboard["generalization_gap"] = (
        leaderboard["train_r2"]
        - leaderboard["r2_mean"]
    )

    print("\n" + "=" * 70)
    print("TUNED REGRESSION LEADERBOARD")
    print("=" * 70)

    print(
        leaderboard.to_string(index=False)
    )

    leaderboard.to_csv(
        report_dir / "m3_tuned_results.csv",
        index=False
    )

    with open(
        report_dir / "m3_best_params.json",
        "w"
    ) as file:

        json.dump(
            best_parameters,
            file,
            indent=4
        )

    best = leaderboard.iloc[0]

    previous_best = pd.read_csv(
        report_dir / "m3_engineered_results.csv"
    )["r2_mean"].max()

    print("\nBest tuned model:", best["model_name"])

    print(
        f"Best tuned R2: "
        f"{best['r2_mean']:.6f}"
    )

    print(
        f"Previous best R2: "
        f"{previous_best:.6f}"
    )

    print(
        f"R2 improvement: "
        f"{best['r2_mean'] - previous_best:+.6f}"
    )

    print(
        f"\nTuning time: "
        f"{time.time() - start_time:.2f} seconds"
    )

    print("Hyperparameter tuning completed!")


if __name__ == "__main__":
    main()
