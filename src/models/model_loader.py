
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

REGRESSION_MODEL_PATH = (
    ARTIFACTS_DIR / "m7_final_regression_model.joblib"
)

CLASSIFICATION_MODEL_PATH = (
    ARTIFACTS_DIR / "m7_final_classification_model.joblib"
)


def load_regression_model():
    if not REGRESSION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final regression model not found: {REGRESSION_MODEL_PATH}"
        )

    return joblib.load(REGRESSION_MODEL_PATH)


def load_classification_model():
    if not CLASSIFICATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final classification model not found: {CLASSIFICATION_MODEL_PATH}"
        )

    return joblib.load(CLASSIFICATION_MODEL_PATH)
