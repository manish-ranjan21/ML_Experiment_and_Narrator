import importlib
from typing import Any

from sklearn.base import BaseEstimator


def resolve_estimator(class_path: str, params: dict[str, Any]) -> BaseEstimator:
    """Dynamically import and instantiate a sklearn estimator from a dotted path."""
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**params)
