import hashlib
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import structlog
import yaml

from src.data.loader import load_and_split
from src.data.schema import DatasetConfig
from src.experimenter.metrics import ExperimentRun, ModelResult, compute_metrics
from src.experimenter.registry import resolve_estimator

logger = structlog.get_logger()


def _hash_config(config_path: str) -> str:
    content = Path(config_path).read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]


def run_experiment(config_path: str) -> ExperimentRun:
    config = yaml.safe_load(Path(config_path).read_text())
    config_hash = _hash_config(config_path)
    run_id = f"run_{uuid.uuid4().hex[:12]}"

    logger.info("experiment.start", run_id=run_id, config=config_path)

    dataset_config = DatasetConfig(
        path=config["dataset"],
        target_column=config["target_column"],
        test_size=config["test_size"],
        random_seed=config["random_seed"],
    )
    data = load_and_split(dataset_config)
    selection_metric = config["selection_metric"]
    results: list[ModelResult] = []

    for model_cfg in config["models"]:
        model_name = model_cfg["name"]
        logger.info("model.train.start", model=model_name, run_id=run_id)

        try:
            estimator = resolve_estimator(model_cfg["estimator"], model_cfg.get("params", {}))

            start = time.perf_counter()
            estimator.fit(data.X_train, data.y_train)
            train_time = time.perf_counter() - start

            y_pred = estimator.predict(data.X_test)
            y_proba = None
            if hasattr(estimator, "predict_proba"):
                y_proba = estimator.predict_proba(data.X_test)[:, 1]

            metrics = compute_metrics(np.array(data.y_test), y_pred, y_proba)

            result = ModelResult(
                model_name=model_name,
                train_time_sec=round(train_time, 4),
                status="success",
                **metrics,
            )
            logger.info("model.train.done", model=model_name, **metrics)

        except Exception as e:
            result = ModelResult(
                model_name=model_name,
                accuracy=0.0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                roc_auc=0.0,
                train_time_sec=0.0,
                status="failed",
                error=str(e),
            )
            logger.error("model.train.failed", model=model_name, error=str(e))

        results.append(result)

    successful = [r for r in results if r.status == "success"]
    if not successful:
        winner = "none"
    else:
        winner = max(successful, key=lambda r: getattr(r, selection_metric)).model_name

    run = ExperimentRun(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc),
        dataset_hash=data.data_hash,
        config_hash=config_hash,
        selection_metric=selection_metric,
        results=results,
        winner=winner,
    )

    logger.info("experiment.done", run_id=run_id, winner=winner)
    return run
