
"""
NestWorth - M4 Hyperparameter Tuning
"""

import time
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    RandomizedSearchCV,
    KFold,
)
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    BaggingRegressor,
)
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
    RANDOM_STATE,
)

from src.evaluation.splitter import get_holdout_split
from src.evaluation.metrics import regression_metrics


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

num_cols = X.select_dtypes(
    include="number"
).columns.tolist()

cat_cols = X.select_dtypes(
    exclude="number"
).columns.tolist()


def build_preprocessor():

    return ColumnTransformer([
        (
            "num",
            SimpleImputer(strategy="median"),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                )),
            ]),
            cat_cols,
        ),
    ])


# Common 5-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# Search spaces
common_params = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [8, 12, 16, 24, None],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6, 8],
    "model__max_features": [0.5, 0.7, 0.9, 1.0],
}

experiments = {
    "Random Forest": (
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        {
            **common_params,
            "model__max_samples": [
                0.7, 0.8, 0.9, None
            ],
        },
    ),

    "Extra Trees": (
        ExtraTreesRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        common_params,
    ),

    "Bagging": (
        BaggingRegressor(
            estimator=DecisionTreeRegressor(
                random_state=RANDOM_STATE,
            ),
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_samples": [0.7, 0.8, 0.9, 1.0],
            "model__max_features": [0.7, 0.9, 1.0],
            "model__estimator__max_depth": [
                8, 12, 16, 24, None
            ],
            "model__estimator__min_samples_leaf": [
                1, 2, 4, 6, 8
            ],
            "model__estimator__min_samples_split": [
                2, 5, 10
            ],
        },
    ),
}


def main():

    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    results = []
    best_models = {}

    for name, (model, params) in experiments.items():

        print("\n" + "=" * 60)
        print("Tuning:", name)

        start = time.time()

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=params,
            n_iter=20,
            scoring="r2",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            refit=True,
            error_score="raise",
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        train_pred = best_model.predict(X_train)
        val_pred = best_model.predict(X_val)

        train_scores = regression_metrics(
            y_train, train_pred
        )

        val_scores = regression_metrics(
            y_val, val_pred
        )

        result = {
            "model": name,
            "cv_r2": search.best_score_,
            "train_r2": train_scores["r2"],
            "val_r2": val_scores["r2"],
            "rmse": val_scores["rmse"],
            "mae": val_scores["mae"],
            "mape": val_scores["mape"],
            "overfit_gap": (
                train_scores["r2"] - val_scores["r2"]
            ),
            "seconds": time.time() - start,
            "best_params": str(search.best_params_),
        }

        results.append(result)
        best_models[name] = best_model

        print("\nBest parameters:")
        print(search.best_params_)

        print(f"CV R2: {search.best_score_:.6f}")
        print(f"Validation R2: {val_scores['r2']:.6f}")
        print(f"RMSE: {val_scores['rmse']:.4f}")

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            best_model,
            f"artifacts/m4_tuned_{filename}.joblib",
        )

        pd.DataFrame(search.cv_results_).to_csv(
            f"reports/m4_cv_{filename}.csv",
            index=False,
        )

        # Save progress after each model
        pd.DataFrame(results).to_csv(
            "reports/m4_tuning_results.csv",
            index=False,
        )

    comparison = pd.DataFrame(results).sort_values(
        "cv_r2",
        ascending=False,
    )

    comparison.to_csv(
        "reports/m4_tuning_results.csv",
        index=False,
    )

    print("\nFINAL TUNING COMPARISON")

    print(comparison[[
        "model",
        "cv_r2",
        "train_r2",
        "val_r2",
        "rmse",
        "overfit_gap",
    ]].to_string(index=False))

    best_name = comparison.iloc[0]["model"]

    joblib.dump(
        best_models[best_name],
        "artifacts/m4_best_tuned.joblib",
    )

    print("\nBest tuned model by CV:", best_name)


if __name__ == "__main__":
    main()
