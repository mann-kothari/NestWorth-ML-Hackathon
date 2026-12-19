
"""
NestWorth - M4 Feature Importance Analysis
"""

from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
    RANDOM_STATE,
)

from src.evaluation.splitter import get_holdout_split


def main():

    df = pd.read_csv("data/raw/nestworth_train.csv")

    X = df.drop(columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ])

    y = df[REGRESSION_TARGET]

    X_train, X_val, y_train, y_val = get_holdout_split(
        X, y, task="regression"
    )

    model = joblib.load(
        "artifacts/m4_best_ensemble.joblib"
    )

    print("Calculating permutation importance...")

    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="r2",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    results = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    })

    results = results.sort_values(
        "importance_mean",
        ascending=False,
    )

    print("\nFEATURE IMPORTANCE RANKING")
    print(results.to_string(index=False))

    Path("reports").mkdir(exist_ok=True)

    results.to_csv(
        "reports/m4_feature_importance.csv",
        index=False,
    )

    plot_data = results.sort_values(
        "importance_mean"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        color="steelblue",
        capsize=3,
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Decrease in validation R2")
    plt.ylabel("Feature")

    plt.title(
        "NestWorth - M4 Ensemble Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        "reports/m4_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nFeature importance saved successfully.")


if __name__ == "__main__":
    main()
