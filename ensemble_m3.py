
"""
NestWorth ML Hackathon
M3 - Regression Ensemble Experiments
"""

import json
import time
import pandas as pd

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingRegressor

from src.config import REPORT_DIR

from src.evaluation.comparison import evaluate_cv
from src.evaluation.splitter import get_cv_splits

from src.features.m3_preprocessing import (
    load_regression_data,
    get_m3_preprocessor
)

from src.features.m3_features import M3FeatureEngineer

from src.models.regression import get_regression_models


# ==========================================
# 1. Ensemble Configurations
# ==========================================

ENSEMBLES = {

    "Lasso_Huber": {
        "Lasso": 0.5,
        "HuberRegressor": 0.5
    },

    "Lasso_ElasticNet": {
        "Lasso": 0.5,
        "ElasticNet": 0.5
    },

    "Top3_Equal": {
        "Lasso": 1,
        "HuberRegressor": 1,
        "ElasticNet": 1
    },

    "Top4_Equal": {
        "Lasso": 1,
        "HuberRegressor": 1,
        "ElasticNet": 1,
        "Ridge": 1
    },

    "Lasso_Focused": {
        "Lasso": 0.60,
        "HuberRegressor": 0.25,
        "ElasticNet": 0.15
    },

    "Top4_Weighted": {
        "Lasso": 0.40,
        "HuberRegressor": 0.30,
        "ElasticNet": 0.20,
        "Ridge": 0.10
    }
}


# ==========================================
# 2. Load Tuned Models
# ==========================================

def load_tuned_models():

    models = get_regression_models()

    params_path = (
        Path(REPORT_DIR) / "m3_best_params.json"
    )

    with open(params_path, "r") as file:
        best_params = json.load(file)

    tuned_models = {}

    for name, params in best_params.items():

        clean_params = {
            key.replace("model__", "", 1): value
            for key, value in params.items()
        }

        model = clone(models[name])

        model.set_params(**clean_params)

        tuned_models[name] = model

    return tuned_models


# ==========================================
# 3. Build Ensemble Pipeline
# ==========================================

def build_ensemble(
    X_engineered,
    tuned_models,
    configuration
):

    estimators = []
    weights = []

    for name, weight in configuration.items():

        estimators.append(
            (name, clone(tuned_models[name]))
        )

        weights.append(weight)

    voting_model = VotingRegressor(
        estimators=estimators,
        weights=weights,
        n_jobs=1
    )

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
            voting_model
        )
    ])

    return pipeline


# ==========================================
# 4. Evaluate Ensembles
# ==========================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("M3 - REGRESSION ENSEMBLE EXPERIMENTS")
    print("=" * 70)

    X, y = load_regression_data()

    X_engineered = (
        M3FeatureEngineer().fit_transform(X)
    )

    tuned_models = load_tuned_models()

    cv_splits = get_cv_splits(
        X,
        y,
        task="regression"
    )

    report_dir = Path(REPORT_DIR)

    summaries = []

    for name, configuration in ENSEMBLES.items():

        print("\nEvaluating:", name)
        print("Weights:", configuration)

        pipeline = build_ensemble(
            X_engineered,
            tuned_models,
            configuration
        )

        results, summary = evaluate_cv(
            model=pipeline,
            X=X,
            y=y,
            task="regression",
            model_name=name,
            cv_splits=cv_splits
        )

        summaries.append(summary)

        results.to_csv(
            report_dir /
            f"m3_ensemble_{name}_folds.csv",
            index=False
        )

        print(
            f"Mean R2: "
            f"{summary['r2_mean']:.6f}"
        )

        print(
            f"Mean RMSE: "
            f"{summary['rmse_mean']:.4f}"
        )

    # ======================================
    # 5. Ensemble Leaderboard
    # ======================================

    leaderboard = pd.DataFrame(summaries)

    leaderboard = leaderboard.sort_values(
        "r2_mean",
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("ENSEMBLE LEADERBOARD")
    print("=" * 70)

    columns = [
        "model_name",
        "r2_mean",
        "r2_std",
        "rmse_mean",
        "mae_mean",
        "mape_mean"
    ]

    print(
        leaderboard[columns].to_string(
            index=False
        )
    )

    leaderboard.to_csv(
        report_dir / "m3_ensemble_results.csv",
        index=False
    )

    # ======================================
    # 6. Compare With Best Single Model
    # ======================================

    tuned_results = pd.read_csv(
        report_dir / "m3_tuned_results.csv"
    )

    best_single = tuned_results.loc[
        tuned_results["r2_mean"].idxmax()
    ]

    best_ensemble = leaderboard.iloc[0]

    improvement = (
        best_ensemble["r2_mean"]
        - best_single["r2_mean"]
    )

    print("\nBest single model:",
          best_single["model_name"])

    print(
        f"Single model R2: "
        f"{best_single['r2_mean']:.6f}"
    )

    print("\nBest ensemble:",
          best_ensemble["model_name"])

    print(
        f"Ensemble R2: "
        f"{best_ensemble['r2_mean']:.6f}"
    )

    print(
        f"R2 improvement: {improvement:+.6f}"
    )

    # ======================================
    # 7. Save Best Ensemble Configuration
    # ======================================

    best_configuration = {
        "ensemble_name":
            best_ensemble["model_name"],

        "weights":
            ENSEMBLES[best_ensemble["model_name"]],

        "r2_mean":
            float(best_ensemble["r2_mean"])
    }

    with open(
        report_dir / "m3_best_ensemble.json",
        "w"
    ) as file:

        json.dump(
            best_configuration,
            file,
            indent=4
        )

    if improvement > 0:

        print("\nEnsemble achieved higher CV R2.")

    else:

        print("\nSingle model remains the CV leader.")

    print(
        f"\nExperiment time: "
        f"{time.time() - start_time:.2f} seconds"
    )

    print("Ensemble experiments completed!")


if __name__ == "__main__":
    main()
