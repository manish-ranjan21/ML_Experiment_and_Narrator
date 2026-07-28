from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


class ModelResult(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_time_sec: float
    status: Literal["success", "failed"]
    error: str | None = None


class ExperimentRun(BaseModel):
    run_id: str
    timestamp: datetime
    dataset_hash: str
    config_hash: str
    selection_metric: str
    results: list[ModelResult]
    winner: str


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="binary", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="binary", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="binary", zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    else:
        metrics["roc_auc"] = 0.0
    return metrics
