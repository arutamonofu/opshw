"""Жизненный цикл классификатора Iris в MLflow Model Registry (практика 7)."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DEFAULT_MODEL_NAME = "iris-classifier"
DEFAULT_EXPERIMENT = "iris-registry"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


@dataclass(frozen=True)
class RegisteredVersion:
    name: str
    version: str
    accuracy: float
    run_id: str


def _configure_mlflow(tracking_uri: str | None = None) -> MlflowClient:
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(DEFAULT_EXPERIMENT)
    return MlflowClient(tracking_uri=uri)


def train_and_register_iris(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    c_value: float = 1.0,
    max_iter: int = 200,
    random_state: int = 42,
    tracking_uri: str | None = None,
) -> RegisteredVersion:
    """Обучает LogisticRegression на Iris и регистрирует новую версию в MLflow."""
    _configure_mlflow(tracking_uri)

    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=random_state,
        stratify=iris.target,
    )

    model = LogisticRegression(C=c_value, max_iter=max_iter, random_state=random_state)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    acc = float(accuracy_score(y_test, preds))
    signature = infer_signature(x_train, model.predict(x_train))

    with mlflow.start_run(run_name=f"iris-C-{c_value}") as run:
        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "C": c_value,
                "max_iter": max_iter,
                "random_state": random_state,
            }
        )
        mlflow.log_metric("accuracy", acc)
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            registered_model_name=model_name,
        )
        version = str(model_info.registered_model_version)
        return RegisteredVersion(
            name=model_name,
            version=version,
            accuracy=acc,
            run_id=run.info.run_id,
        )


def set_model_alias(
    model_name: str,
    version: str | int,
    alias: str = "champion",
    tracking_uri: str | None = None,
) -> None:
    """Назначает алиас (например, champion) указанной версии модели."""
    client = _configure_mlflow(tracking_uri)
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(version),
    )


def load_model_by_version(
    model_name: str = DEFAULT_MODEL_NAME,
    version: str | int = 1,
    tracking_uri: str | None = None,
) -> Any:
    """Загружает модель по номеру версии (`models:/name/version`)."""
    _configure_mlflow(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}/{version}")


def load_model_by_alias(
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = "champion",
    tracking_uri: str | None = None,
) -> Any:
    """Загружает модель по алиасу (`models:/name@alias`)."""
    _configure_mlflow(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")


def run_lifecycle_demo(
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Регистрирует две версии модели и демонстрирует переключение алиаса champion."""
    v1 = train_and_register_iris(
        model_name=model_name,
        c_value=0.05,
        max_iter=200,
        tracking_uri=tracking_uri,
    )
    v2 = train_and_register_iris(
        model_name=model_name,
        c_value=5.0,
        max_iter=200,
        tracking_uri=tracking_uri,
    )

    set_model_alias(model_name, v1.version, alias="champion", tracking_uri=tracking_uri)
    client = _configure_mlflow(tracking_uri)
    first_champion = str(
        client.get_model_version_by_alias(model_name, "champion").version
    )

    set_model_alias(model_name, v2.version, alias="champion", tracking_uri=tracking_uri)
    second_champion = str(
        client.get_model_version_by_alias(model_name, "champion").version
    )

    return {
        "v1": v1,
        "v2": v2,
        "first_champion": first_champion,
        "second_champion": second_champion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MLflow Model Registry для Iris")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()

    result = run_lifecycle_demo(
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
    )
    v1: RegisteredVersion = result["v1"]
    v2: RegisteredVersion = result["v2"]
    print(f"Registered {v1.name} v{v1.version} (accuracy={v1.accuracy:.4f})")
    print(f"Registered {v2.name} v{v2.version} (accuracy={v2.accuracy:.4f})")
    print(
        f"Alias @champion switched: v{result['first_champion']} -> v{result['second_champion']}"
    )


if __name__ == "__main__":
    main()
