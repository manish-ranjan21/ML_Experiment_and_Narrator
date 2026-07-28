from pydantic import BaseModel, field_validator
import pandas as pd


class DatasetConfig(BaseModel):
    path: str
    target_column: str
    test_size: float
    random_seed: int

    @field_validator("test_size")
    @classmethod
    def valid_split(cls, v: float) -> float:
        if not 0.05 <= v <= 0.5:
            raise ValueError("test_size must be between 0.05 and 0.5")
        return v


class LoadedDataset(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    data_hash: str
    n_features: int
    n_samples: int
