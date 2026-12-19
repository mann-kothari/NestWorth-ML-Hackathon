
"""
NestWorth ML Hackathon
M3 - Advanced V2 Feature Optimization
"""

import time
import json
import pandas as pd

from pathlib import Path

from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV

from src.config import REPORT_DIR

from src.evaluation.splitter import get_cv_splits

from src.features.m3_preprocessing import (
    load_regression_data
)

from src.features.m3_features_v2 import (
    M3FeatureEngineerV2
)

from src.models.regression import (
    get_regression_models
)


# ==========================================
# 1. Dynamic Preprocessing
# ==========================================

def get_v2_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(
                    dtype_include="number"
                )
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(
                    dtype_exclude="number"
                )
            )
        ],
        remainder="drop",
        sparse_threshold=0
    )


# ==========================================
# 2. Hyperparameter Search Spaces
# ==========================================

PARAM_GRIDS = {

    "Lasso": {
        "model__alpha": [
            0.005, 0.01, 0.025,
            0.05, 0.075, 0.1,
            0.15, 0.2, 0.3
        ]
    },

    "Ridge": {
        "model__alpha": [
            0.1, 1, 5, 10,
            25, 50, 100, 200
        ]
    },

    "ElasticNet": {
        "model__alpha": [
            0.01, 0.025, 0.05,
            0.075, 0.1, 0.2
        ],

        "model__l1_ratio": [
            0.5, 0.75, 0.9, 0.95
        ]
    },

    "HuberRegressor": {
        "model__alpha": [
            0.01, 0.1, 1, 5, 10
        ],

        "model__epsilon": [
            1.35, 1.5, 1.75, 2.0
        ]
    }
}


# ==========================================
# 3. Build V2 Model Pipeline
# ==========================================

def build_v2_pipeline(model):

    return Pipeline([
        (
            "feature_engineering",
            M3FeatureEngineerV2()
        ),
        (
            "preprocessor",
            get_v2_preprocessor()
        ),
        (
            "model",
            model
        )
    ])


# ==========================================
# 4. Main Experiment
# ==========================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("M3 - ADVANCED V2 FEATURE OPTIMIZATION")
    print("=" * 70)

    X, y = load_regression_data()

    print("\nOriginal features:", X.shape)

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

    summaries = []
    best_parameters = {}

    # ======================================
    # 5. Tune Models With V2 Features
    # ======================================

    for name, param_grid in PARAM_GRIDS.items():

        print("\n" + "=" * 70)
        print("Optimizing:", name)
        print("=" * 70)

        pipeline = build_v2_pipeline(
            models[name]
        )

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

        index = search.best_index_
        results = search.cv_results_

        summary = {
            "model_name": name,

            "r2_mean":
                search.best_score_,

            "r2_std":
                results["std_test_r2"][index],

            "rmse_mean":
                -results["mean_test_rmse"][index],

            "mae_mean":
                -results["mean_test_mae"][index],

            "mape_mean":
                -100 * results["mean_test_mape"][index],

            "train_r2":
                results["mean_train_r2"][index]
        }

        summary["generalization_gap"] = (
            summary["train_r2"]
            - summary["r2_mean"]
        )

        summaries.append(summary)

        best_parameters[name] = (
            search.best_params_
        )

        print("\nBest parameters:")
        print(search.best_params_)

        print(
            f"Best CV R2: "
            f"{search.best_score_:.6f}"
        )

        pd.DataFrame(results).to_csv(
            report_dir /
            f"m3_v2_tuning_{name}.csv",
            index=False
        )

    # ======================================
    # 6. V2 Leaderboard
    # ======================================

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        "r2_mean",
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("V2 OPTIMIZED LEADERBOARD")
    print("=" * 70)

    print(
        leaderboard.to_string(index=False)
    )

    leaderboard.to_csv(
        report_dir / "m3_v2_results.csv",
        index=False
    )

    with open(
        report_dir / "m3_v2_best_params.json",
        "w"
    ) as file:

        json.dump(
            best_parameters,
            file,
            indent=4
        )

    # ======================================
    # 7. Compare V1 and V2
    # ======================================

    v1_results = pd.read_csv(
        report_dir / "m3_tuned_results.csv"
    )

    comparison = v1_results[
        ["model_name", "r2_mean", "rmse_mean"]
    ].merge(
        leaderboard[
            ["model_name", "r2_mean", "rmse_mean"]
        ],
        on="model_name",
        suffixes=("_v1", "_v2")
    )

    comparison["r2_improvement"] = (
        comparison["r2_mean_v2"]
        - comparison["r2_mean_v1"]
    )

    comparison["rmse_reduction"] = (
        comparison["rmse_mean_v1"]
        - comparison["rmse_mean_v2"]
    )

    comparison = comparison.sort_values(
        "r2_mean_v2",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("V1 VS V2 PERFORMANCE COMPARISON")
    print("=" * 70)

    print(
        comparison.to_string(index=False)
    )

    comparison.to_csv(
        report_dir / "m3_v1_v2_comparison.csv",
        index=False
    )

    # ======================================
    # 8. Identify Overall Champion
    # ======================================

    best_v1 = v1_results.loc[
        v1_results["r2_mean"].idxmax()
    ]

    best_v2 = leaderboard.iloc[0]

    improvement = (
        best_v2["r2_mean"]
        - best_v1["r2_mean"]
    )

    print("\nBest V1 model:", best_v1["model_name"])
    print(f"Best V1 R2: {best_v1['r2_mean']:.6f}")

    print("\nBest V2 model:", best_v2["model_name"])
    print(f"Best V2 R2: {best_v2['r2_mean']:.6f}")

    print(f"\nR2 improvement: {improvement:+.6f}")

    if improvement > 0:
        print("V2 achieved higher CV R2.")
    else:
        print("V1 remains the CV leader.")

    print(
        f"\nExperiment time: "
        f"{time.time() - start_time:.2f} seconds"
    )

    print("V2 optimization completed!")


if __name__ == "__main__":
    main()
