
import joblib
from pathlib import Path

# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of saved models
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_regression_model():

    model_path = ARTIFACTS_DIR / "regression_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Regression model not found: {model_path}"
        )

    return joblib.load(model_path)


def load_classification_model():

    model_path = ARTIFACTS_DIR / "classification_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Classification model not found: {model_path}"
        )

    return joblib.load(model_path)
