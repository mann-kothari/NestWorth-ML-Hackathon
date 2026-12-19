
import pandas as pd

from sklearn.model_selection import train_test_split

from src.features.preprocessing import get_preprocessor

# Load training dataset
df = pd.read_csv(
    "data/raw/nestworth_train.csv"
)

# Separate input features
X = df.drop(
    columns=[
        "id",
        "price_lakh",
        "sold_30d"
    ]
)

# Holdout split
X_train, X_valid = train_test_split(
    X,
    test_size=0.20,
    random_state=42
)

print("Starting preprocessing tests...\n")

for model_type in ["linear", "tree", "ann"]:

    print(f"Testing {model_type} preprocessing...")

    preprocessor = get_preprocessor(
        model_type=model_type
    )

    # Fit on training data only
    X_train_processed = (
        preprocessor.fit_transform(X_train)
    )

    # Transform validation data
    X_valid_processed = (
        preprocessor.transform(X_valid)
    )

    # Verify shapes
    assert X_train_processed.shape[0] == len(X_train)
    assert X_valid_processed.shape[0] == len(X_valid)

    assert (
        X_train_processed.shape[1]
        == X_valid_processed.shape[1]
    )

    # Verify finite values
    import numpy as np

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_valid_processed).all()

    print("Training shape:", X_train_processed.shape)
    print("Validation shape:", X_valid_processed.shape)
    print("PASSED!\n")

print("All preprocessing configurations passed!")
