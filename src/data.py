
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .config import DATA_PATH, FEATURES, TARGET, RANDOM_STATE, TEST_SIZE
except ImportError:
    from config import DATA_PATH, FEATURES, TARGET, RANDOM_STATE, TEST_SIZE


def load_data():
    df = pd.read_csv(DATA_PATH, sep=";")
    df = df[FEATURES + [TARGET]].copy()
    df[TARGET] = df[TARGET].map({"no": 0, "yes": 1})
    return df


def split_data(df):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
