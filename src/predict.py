
import pandas as pd

from src.models.model_loader import (
    load_regression_model,
    load_classification_model,
)


def predict_property(property_data):
    input_df = pd.DataFrame([property_data])

    # Load final M7 artifacts
    regression_artifact = load_regression_model()
    classification_artifact = load_classification_model()

    # Apply saved preprocessing
    X_reg = regression_artifact["preprocessor"].transform(input_df)
    X_clf = classification_artifact["preprocessor"].transform(input_df)

    # Generate predictions
    predicted_price = regression_artifact["model"].predict(X_reg)[0]

    sale_probability = classification_artifact["model"].predict_proba(
        X_clf
    )[0][1]

    # Use threshold saved with the M7 classification artifact
    threshold = float(classification_artifact["threshold"])
    likely_to_sell = sale_probability >= threshold

    return {
        "predicted_price": round(float(predicted_price), 2),
        "sale_probability": round(float(sale_probability), 4),
        "classification_threshold": threshold,
        "likely_to_sell": bool(likely_to_sell),
    }
