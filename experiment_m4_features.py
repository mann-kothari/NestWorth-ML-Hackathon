
"""
NestWorth - M4 Feature Engineering Experiment
"""

import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import (
    ColumnTransformer,
    make_column_selector,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingRegressor
from sklearn.model_selection import (
    KFold,
    cross_val_predict,
)
from sklearn.metrics import r2_score

from src.models.m4_features import M4FeatureEngineer

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
    RANDOM_STATE,
)

from src.evaluation.splitter import get_holdout_split
from src.evaluation.metrics import regression_metrics


def build_preprocessor():

    return ColumnTransformer([
        (
            "num",
            SimpleImputer(strategy="median"),
            make_column_selector(dtype_include="number"),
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
            make_column_selector(dtype_exclude="number"),
        ),
    ])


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

    extra_trees = joblib.load(
        "artifacts/m4_tuned_extra_trees.joblib"
    ).named_steps["model"]

    bagging = joblib.load(
        "artifacts/m4_tuned_bagging.joblib"
    ).named_steps["model"]

    ensemble = VotingRegressor(
        estimators=[
            ("extra_trees", clone(extra_trees)),
            ("bagging", clone(bagging)),
        ],
        weights=[0.5, 0.5],
        n_jobs=1,
    )

    pipeline = Pipeline([
        ("feature_engineering", M4FeatureEngineer()),
        ("preprocessor", build_preprocessor()),
        ("model", ensemble),
    ])

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("Original features:", X.shape[1])

    engineered = M4FeatureEngineer().transform(X_train)

    print("Engineered features:", engineered.shape[1])

    print("\nGenerating OOF predictions...")

    oof_predictions = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        n_jobs=1,
    )

    oof_r2 = r2_score(y_train, oof_predictions)

    print("\nTraining final pipeline...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    scores = regression_metrics(
        y_val, predictions
    )

    results = {
        "model": "Feature Engineered Ensemble",
        "oof_r2": oof_r2,
        **scores,
    }

    print("\nFEATURE ENGINEERING RESULTS")

    for key, value in results.items():
        print(f"{key}: {value}")

    pd.DataFrame([results]).to_csv(
        "reports/m4_feature_results.csv",
        index=False,
    )

    pd.DataFrame({
        ID_COLUMN: df.loc[
            X_val.index, ID_COLUMN
        ].to_numpy(),
        "actual_price": y_val.to_numpy(),
        "predicted_price": predictions,
    }).to_csv(
        "reports/m4_feature_validation_predictions.csv",
        index=False,
    )

    joblib.dump(
        pipeline,
        "artifacts/m4_feature_ensemble.joblib",
        compress=3,
    )

    print("\nPrevious ensemble OOF R2: 0.823519")
    print("New ensemble OOF R2:", oof_r2)

    print("\nPrevious validation R2: 0.835737")
    print("New validation R2:", scores["r2"])


if __name__ == "__main__":
    main()
