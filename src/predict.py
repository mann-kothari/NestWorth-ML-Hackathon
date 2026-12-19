
import pandas as pd

from src.models.model_loader import (
    load_regression_model,
    load_classification_model
)


def predict_property(property_data):

    # Convert property details into a DataFrame
    input_df = pd.DataFrame([property_data])

    # Load trained models
    regression_model = load_regression_model()
    classification_model = load_classification_model()

    # Predict property price
    predicted_price = regression_model.predict(input_df)[0]

    # Predict probability of sale within 30 days
    sale_probability = classification_model.predict_proba(
        input_df
    )[0][1]

    return {
        "predicted_price": round(float(predicted_price), 2),
        "sale_probability": round(float(sale_probability), 4)
    }
