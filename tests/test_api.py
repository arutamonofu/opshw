from pathlib import Path

import pytest
from fastapi import HTTPException

from opshw.api import IrisFeatures, create_app
from opshw.iris_train import train_iris


def _find_endpoint(app, path: str):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"Route {path} not found")


def test_api_health_and_predict_two_classes(tmp_path: Path) -> None:
    train_iris(models_dir=tmp_path, model_version="v1")
    app = create_app(model_dir=tmp_path, model_version="v1", app_env="test")

    health_fn = _find_endpoint(app, "/health")
    predict_fn = _find_endpoint(app, "/predict")

    health = health_fn()
    assert health.status == "ok"
    assert health.model_version == "v1"
    assert health.app_env == "test"

    setosa = predict_fn(
        IrisFeatures(
            sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
        )
    )
    virginica = predict_fn(
        IrisFeatures(
            sepal_length=6.9, sepal_width=3.1, petal_length=5.4, petal_width=2.1
        )
    )
    assert setosa.class_name == "setosa"
    assert virginica.class_name == "virginica"
    assert setosa.model_version == virginica.model_version == "v1"
    assert abs(sum(setosa.probabilities.values()) - 1.0) < 0.02


def test_api_key_dependency_rejects_invalid_key(tmp_path: Path) -> None:
    train_iris(models_dir=tmp_path, model_version="v1")
    app = create_app(model_dir=tmp_path, model_version="v1", api_key="secret-123")

    predict_route = next(
        r for r in app.routes if getattr(r, "path", None) == "/predict"
    )
    dep = predict_route.dependant.dependencies[0].call

    with pytest.raises(HTTPException) as exc_info:
        dep(x_api_key="wrong")
    assert exc_info.value.status_code == 401

    assert dep(x_api_key="secret-123") is None
