
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "bank_data" / "bank-full.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Prediction features available before the campaign
NUMERIC_FEATURES = [
    "age",
    "balance"
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "y"

# Business decision
CALLING_CAPACITY = 0.20
DECISION_THRESHOLD = 0.50
MODEL_VERSION = "1.0.0"

EXPERIMENT_NAME = "Bank_Marketing_Prediction"
