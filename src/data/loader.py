import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data.schema import DatasetConfig, LoadedDataset


def compute_data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:16]


def load_and_split(config: DatasetConfig) -> LoadedDataset:
    df = pd.read_csv(config.path)

    if config.target_column not in df.columns:
        raise ValueError(f"Target column '{config.target_column}' not in dataset")

    data_hash = compute_data_hash(df)

    y = df[config.target_column]
    X = df.drop(columns=[config.target_column])

    # Encode categorical columns
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)
        y = pd.Series(y)

    # Drop any remaining non-numeric
    X = X.select_dtypes(include=["number"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_seed, stratify=y
    )

    return LoadedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        data_hash=data_hash,
        n_features=X.shape[1],
        n_samples=len(df),
    )
