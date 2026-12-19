
"""
NestWorth - M4 Tree and Bagging Training
"""

import time
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import (
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    ID_COLUMN,
)

from src.models.trees import get_tree_models
from src.evaluation.splitter import get_holdout_split
from src.evaluation.metrics import regression_metrics


# 1. Load dataset
df = pd.read_csv("data/raw/nestworth_train.csv")

print("Dataset shape:", df.shape)


# 2. Separate features and target
X = df.drop(
    columns=[
        ID_COLUMN,
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ]
)

y = df[REGRESSION_TARGET]


# 3. Identify feature types
numerical_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)


# 4. Build preprocessing pipeline
def build_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    return ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_features,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features,
        ),
    ])


# 5. Use team's common holdout split
X_train, X_val, y_train, y_val = get_holdout_split(
    X,
    y,
    task="regression",
)

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# 6. Initialize models
models = get_tree_models()

results = []
trained_models = {}


# 7. Train and evaluate each model
for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    start_time = time.time()

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    val_pred = pipeline.predict(X_val)

    train_scores = regression_metrics(
        y_train,
        train_pred,
    )

    val_scores = regression_metrics(
        y_val,
        val_pred,
    )

    elapsed = time.time() - start_time

    result = {
        "model": name,
        "train_r2": train_scores["r2"],
        "val_r2": val_scores["r2"],
        "rmse": val_scores["rmse"],
        "mae": val_scores["mae"],
        "mape": val_scores["mape"],
        "overfit_gap": (
            train_scores["r2"] - val_scores["r2"]
        ),
        "training_seconds": elapsed,
    }

    results.append(result)
    trained_models[name] = pipeline

    print(f"Train R2: {result['train_r2']:.6f}")
    print(f"Validation R2: {result['val_r2']:.6f}")
    print(f"RMSE: {result['rmse']:.4f}")
    print(f"MAE: {result['mae']:.4f}")
    print(f"MAPE: {result['mape']:.4f}%")
    print(f"Overfit gap: {result['overfit_gap']:.6f}")
    print(f"Time: {elapsed:.2f} seconds")


# 8. Compare all models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="val_r2",
    ascending=False,
)

print("\n" + "=" * 70)
print("M4 MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# 9. Save evaluation report
Path("reports").mkdir(exist_ok=True)
Path("artifacts").mkdir(exist_ok=True)

results_df.to_csv(
    "reports/m4_baseline_results.csv",
    index=False,
)


# 10. Save best baseline model
best_model_name = results_df.iloc[0]["model"]
best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "artifacts/m4_best_baseline.joblib",
)

# Save aligned validation predictions
validation_predictions = pd.DataFrame({
    ID_COLUMN: df.loc[X_val.index, ID_COLUMN].to_numpy(),
    "actual_price": y_val.to_numpy(),
    "predicted_price": best_model.predict(X_val),
})

validation_predictions.to_csv(
    "reports/m4_validation_predictions.csv",
    index=False,
)

print("\nBest baseline model:", best_model_name)
print("Best validation R2:", results_df.iloc[0]["val_r2"])

print("\nModel saved successfully.")
print("Evaluation report saved successfully.")
