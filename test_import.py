
print("Starting NestWorth import tests...\n")

try:
    from src.config import *
    print("[SUCCESS] Config imported")

except Exception as e:
    print("[FAILED] Config:", e)


try:
    from src.evaluation.metrics import (
        regression_metrics,
        classification_metrics
    )
    print("[SUCCESS] Evaluation metrics imported")

except Exception as e:
    print("[FAILED] Evaluation metrics:", e)


try:
    from src.evaluation.splitter import (
        get_regression_cv,
        get_classification_cv
    )
    print("[SUCCESS] Validation splitter imported")

except Exception as e:
    print("[FAILED] Validation splitter:", e)


try:
    from src.models.regression import *
    print("[SUCCESS] Regression module imported")

except Exception as e:
    print("[FAILED] Regression module:", e)


try:
    from src.models.classification import *
    print("[SUCCESS] Classification module imported")

except Exception as e:
    print("[FAILED] Classification module:", e)


try:
    from src.features.preprocessing import *
    print("[SUCCESS] Preprocessing module imported")

except Exception as e:
    print("[FAILED] Preprocessing module:", e)


print("\nImport testing completed!")
