
"""
NestWorth - M4 Tree Ensemble Experiment
"""

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.base import clone
from sklearn.ensemble import VotingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
    RANDOM_STATE,
)

from src.evaluation.splitter import get_holdout_split
from src.evaluation.metrics import regression_metrics


def main():

    # Load dataset
    df = pd.read_csv("data/raw/nestworth_train.csv")

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = df[REGRESSION_TARGET]

    X_train, X_val, y_train, y_val = get_holdout_split(
        X,
        y,
        task="regression",
    )

    # Load previously trained pipelines
    models = {
        "baseline_rf": joblib.load(
            "artifacts/m4_best_baseline.joblib"
        ),
        "tuned_rf": joblib.load(
            "artifacts/m4_tuned_random_forest.joblib"
        ),
        "extra_trees": joblib.load(
            "artifacts/m4_tuned_extra_trees.joblib"
        ),
        "bagging": joblib.load(
            "artifacts/m4_tuned_bagging.joblib"
        ),
    }

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Generate out-of-fold predictions
    oof_predictions = {}
    validation_predictions = {}

    for name, model in models.items():

        print(f"Generating OOF predictions: {name}")

        oof_predictions[name] = cross_val_predict(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            n_jobs=1,
        )

        validation_predictions[name] = model.predict(
            X_val
        )

        print(
            "OOF R2:",
            r2_score(
                y_train,
                oof_predictions[name],
            ),
        )

    # Predefined ensemble combinations
    experiments = {
        "Baseline RF + Bagging": {
            "baseline_rf": 0.5,
            "bagging": 0.5,
        },

        "Extra Trees + Bagging": {
            "extra_trees": 0.5,
            "bagging": 0.5,
        },

        "Three Model Equal": {
            "baseline_rf": 1 / 3,
            "extra_trees": 1 / 3,
            "bagging": 1 / 3,
        },

        "Four Model Equal": {
            "baseline_rf": 0.25,
            "tuned_rf": 0.25,
            "extra_trees": 0.25,
            "bagging": 0.25,
        },

        "Bagging Heavy": {
            "baseline_rf": 0.2,
            "extra_trees": 0.2,
            "bagging": 0.6,
        },

        "Extra Trees Heavy": {
            "baseline_rf": 0.2,
            "extra_trees": 0.6,
            "bagging": 0.2,
        },

        "Bagging Only": {
            "bagging": 1.0,
        },

        "Extra Trees Only": {
            "extra_trees": 1.0,
        },

        "Baseline RF Only": {
            "baseline_rf": 1.0,
        },

        "Tuned RF Only": {
            "tuned_rf": 1.0,
        },
    }

    results = []

    for name, weights in experiments.items():

        oof_pred = sum(
            weight * oof_predictions[model_name]
            for model_name, weight in weights.items()
        )

        val_pred = sum(
            weight * validation_predictions[model_name]
            for model_name, weight in weights.items()
        )

        scores = regression_metrics(
            y_val,
            val_pred,
        )

        results.append({
            "experiment": name,
            "oof_r2": r2_score(y_train, oof_pred),
            "val_r2": scores["r2"],
            "rmse": scores["rmse"],
            "mae": scores["mae"],
            "mape": scores["mape"],
            "weights": str(weights),
        })

    comparison = pd.DataFrame(results).sort_values(
        "oof_r2",
        ascending=False,
    )

    print("\nENSEMBLE COMPARISON")
    print(comparison[[
        "experiment",
        "oof_r2",
        "val_r2",
        "rmse",
    ]].to_string(index=False))

    Path("reports").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)

    comparison.to_csv(
        "reports/m4_ensemble_results.csv",
        index=False,
    )

    # Select best combination using OOF score
    best_name = comparison.iloc[0]["experiment"]
    best_weights = experiments[best_name]

    print("\nBest OOF experiment:", best_name)
    print("Weights:", best_weights)

    ensemble = VotingRegressor(
        estimators=[
            (name, clone(models[name]))
            for name in best_weights
        ],
        weights=list(best_weights.values()),
        n_jobs=1,
    )

    ensemble.fit(X_train, y_train)

    joblib.dump(
        ensemble,
        "artifacts/m4_best_ensemble.joblib",
        compress=3,
    )

    final_predictions = ensemble.predict(X_val)

    pd.DataFrame({
        ID_COLUMN: df.loc[
            X_val.index, ID_COLUMN
        ].to_numpy(),
        "actual_price": y_val.to_numpy(),
        "predicted_price": final_predictions,
    }).to_csv(
        "reports/m4_ensemble_validation_predictions.csv",
        index=False,
    )

    print("\nFinal ensemble metrics:")
    print(regression_metrics(
        y_val,
        final_predictions,
    ))

    print("\nEnsemble experiment completed.")


if __name__ == "__main__":
    main()
