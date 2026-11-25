"""Data loading, split and CV setup shared by the notebooks and the app."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
TARGET = "income"

# columns used by the final pipeline (fnlwgt and education are removed in week 2)
FORM_FEATURES = [
    "age", "workclass", "education-num", "marital-status", "occupation", "relationship",
    "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
SCORING = "average_precision"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def load_adult(data_dir=DATA_DIR):
    """adult.data + adult.test, "?" as missing, duplicates removed (48,790 rows)."""
    data_dir = Path(data_dir)
    read = dict(names=COLUMNS, skipinitialspace=True, na_values="?")
    train = pd.read_csv(data_dir / "adult.data", **read)
    test = pd.read_csv(data_dir / "adult.test", skiprows=1, **read)
    df = pd.concat([train, test], ignore_index=True)
    df[TARGET] = df[TARGET].str.rstrip(".")
    return df.drop_duplicates()


def split(df=None):
    """Stratified 80/20 split, same as in the week 2 notebook."""
    if df is None:
        df = load_adult()
    X = df.drop(columns=TARGET)
    y = (df[TARGET] == ">50K").astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
