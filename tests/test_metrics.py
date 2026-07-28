import numpy as np

from src.experimenter.metrics import compute_metrics


def test_perfect_predictions():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.95])

    metrics = compute_metrics(y_true, y_pred, y_proba)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_no_proba():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])

    metrics = compute_metrics(y_true, y_pred, None)

    assert metrics["accuracy"] == 0.75
    assert metrics["roc_auc"] == 0.0


def test_all_wrong():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])

    metrics = compute_metrics(y_true, y_pred, None)

    assert metrics["accuracy"] == 0.0
    assert metrics["f1"] == 0.0
