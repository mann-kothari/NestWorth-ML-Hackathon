
# ==========================================
# NestWorth - Common Configuration
# ==========================================

RANDOM_STATE = 42

# Dataset paths
TRAIN_PATH = "data/raw/nestworth_train.csv"
TEST_PATH = "data/raw/nestworth_test.csv"
SAMPLE_SUBMISSION_PATH = "data/raw/nestworth_sample_submission.csv"

# Target columns
REGRESSION_TARGET = "price_lakh"
CLASSIFICATION_TARGET = "sold_30d"

# Identifier
ID_COLUMN = "id"

# Validation settings
VALIDATION_SIZE = 0.20
N_SPLITS = 5
SHUFFLE = True

# Scoring
PRIMARY_REGRESSION_METRIC = "r2"
PRIMARY_CLASSIFICATION_METRIC = "roc_auc"

# Leaderboard weights
REGRESSION_WEIGHT = 0.50
CLASSIFICATION_WEIGHT = 0.50

# Model output directories
ARTIFACT_DIR = "artifacts"
REPORT_DIR = "reports"
SUBMISSION_DIR = "submissions"
