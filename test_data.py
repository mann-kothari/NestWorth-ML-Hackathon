
import pandas as pd
from pathlib import Path

# Dataset paths
TRAIN_PATH = Path("data/raw/nestworth_train.csv")
TEST_PATH = Path("data/raw/nestworth_test.csv")
SAMPLE_PATH = Path("data/raw/nestworth_sample_submission.csv")

print("Starting dataset loading test...\n")

# Check file existence
for path in [TRAIN_PATH, TEST_PATH, SAMPLE_PATH]:
    print(f"{path}: {'FOUND' if path.exists() else 'NOT FOUND'}")

# Load datasets
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sample = pd.read_csv(SAMPLE_PATH)

print("\nDataset loading successful!")

print("\nTrain shape:", train.shape)
print("Test shape:", test.shape)
print("Sample submission shape:", sample.shape)

print("\nTraining columns:")
print(train.columns.tolist())

print("\nMissing values:")
print(train.isnull().sum())

print("\nTarget summary:")
print(train[["price_lakh", "sold_30d"]].describe())

# Basic validation
assert "price_lakh" in train.columns
assert "sold_30d" in train.columns
assert "id" in train.columns
assert len(test) == len(sample)

print("\nAll basic dataset checks passed!")
