import tempfile
from pathlib import Path

import pandas as pd
import yaml

from src.experimenter.runner import run_experiment


def _create_test_dataset(tmp_dir: Path) -> Path:
    """Create a minimal binary classification dataset."""
    import numpy as np

    np.random.seed(42)
    n = 100
    X = np.random.randn(n, 3)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    df = pd.DataFrame(X, columns=["f1", "f2", "f3"])
    df["target"] = y
    path = tmp_dir / "test_data.csv"
    df.to_csv(path, index=False)
    return path


def test_run_experiment_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        data_path = _create_test_dataset(tmp_dir)

        config = {
            "dataset": str(data_path),
            "target_column": "target",
            "test_size": 0.2,
            "random_seed": 42,
            "selection_metric": "f1",
            "models": [
                {
                    "name": "logistic_regression",
                    "estimator": "sklearn.linear_model.LogisticRegression",
                    "params": {"max_iter": 100, "random_state": 42},
                },
                {
                    "name": "random_forest",
                    "estimator": "sklearn.ensemble.RandomForestClassifier",
                    "params": {"n_estimators": 10, "random_state": 42},
                },
            ],
        }
        config_path = tmp_dir / "config.yaml"
        config_path.write_text(yaml.dump(config))

        run = run_experiment(str(config_path))

        assert run.run_id.startswith("run_")
        assert len(run.results) == 2
        assert all(r.status == "success" for r in run.results)
        assert run.winner in ["logistic_regression", "random_forest"]
        assert run.selection_metric == "f1"
        assert all(r.f1 > 0 for r in run.results)


def test_failed_model_does_not_crash_batch():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        data_path = _create_test_dataset(tmp_dir)

        config = {
            "dataset": str(data_path),
            "target_column": "target",
            "test_size": 0.2,
            "random_seed": 42,
            "selection_metric": "f1",
            "models": [
                {
                    "name": "bad_model",
                    "estimator": "sklearn.nonexistent.FakeClassifier",
                    "params": {},
                },
                {
                    "name": "logistic_regression",
                    "estimator": "sklearn.linear_model.LogisticRegression",
                    "params": {"max_iter": 100, "random_state": 42},
                },
            ],
        }
        config_path = tmp_dir / "config.yaml"
        config_path.write_text(yaml.dump(config))

        run = run_experiment(str(config_path))

        assert len(run.results) == 2
        assert run.results[0].status == "failed"
        assert run.results[1].status == "success"
        assert run.winner == "logistic_regression"
