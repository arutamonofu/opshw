"""Жизненный цикл классификатора Iris в MLflow Model Registry."""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DEFAULT_MODEL_NAME = "iris-classifier"
DEFAULT_EXPERIMENT = "iris-registry"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def setup_mlflow(tracking_uri=None):
    """Настраивает адрес сервера MLflow и возвращает клиент для работы с реестром."""
    # Приоритет: явный аргумент -> переменная окружения -> локальный файл sqlite
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(DEFAULT_EXPERIMENT)
    return MlflowClient(tracking_uri=uri)


def train_and_register_iris(
    model_name=DEFAULT_MODEL_NAME,
    c_value=1.0,
    max_iter=200,
    random_state=42,
    tracking_uri=None,
):
    """Обучает модель на Iris и регистрирует новую версию в MLflow Model Registry."""
    setup_mlflow(tracking_uri)

    # Встроенный учебный датасет Iris: 150 цветков, 4 измерения, 3 класса
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=random_state,
        stratify=iris.target,  # сохраняем пропорции классов в train и test
    )

    model = LogisticRegression(C=c_value, max_iter=max_iter, random_state=random_state)
    model.fit(x_train, y_train)
    acc = float(accuracy_score(y_test, model.predict(x_test)))

    with mlflow.start_run(run_name=f"iris-C-{c_value}") as run:
        mlflow.log_params({"C": c_value, "max_iter": max_iter})
        mlflow.log_metric("accuracy", acc)
        # registered_model_name автоматически создаёт новую версию модели (1, 2, ...) в реестре
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=model_name,
        )
        return {
            "name": model_name,
            "version": str(model_info.registered_model_version),
            "accuracy": acc,
            "run_id": run.info.run_id,
        }


def set_model_alias(model_name, version, alias="champion", tracking_uri=None):
    """Назначает алиас (например, @champion) указанной версии модели."""
    client = setup_mlflow(tracking_uri)
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(version),
    )


def load_model_by_version(model_name=DEFAULT_MODEL_NAME, version=1, tracking_uri=None):
    """Загружает модель по точному номеру версии: models:/имя/версия."""
    setup_mlflow(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}/{version}")


def load_model_by_alias(
    model_name=DEFAULT_MODEL_NAME, alias="champion", tracking_uri=None
):
    """Загружает модель по алиасу: models:/имя@алиас (код сервиса не меняется при обновлении)."""
    setup_mlflow(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")


def run_lifecycle_demo(model_name=DEFAULT_MODEL_NAME, tracking_uri=None):
    """Регистрирует две версии модели и показывает переключение алиаса @champion."""
    v1 = train_and_register_iris(
        model_name=model_name, c_value=0.05, tracking_uri=tracking_uri
    )
    v2 = train_and_register_iris(
        model_name=model_name, c_value=5.0, tracking_uri=tracking_uri
    )

    client = setup_mlflow(tracking_uri)

    # Сначала назначаем чемпионом версию 1
    set_model_alias(
        model_name, v1["version"], alias="champion", tracking_uri=tracking_uri
    )
    # Приводим version к str, чтобы тип совпадал между разными версиями API MLflow
    first_champion = str(
        client.get_model_version_by_alias(model_name, "champion").version
    )

    # Затем переключаем @champion на версию 2
    set_model_alias(
        model_name, v2["version"], alias="champion", tracking_uri=tracking_uri
    )
    second_champion = str(
        client.get_model_version_by_alias(model_name, "champion").version
    )

    return {
        "v1": v1,
        "v2": v2,
        "first_champion": first_champion,
        "second_champion": second_champion,
    }


def main():
    parser = argparse.ArgumentParser(description="MLflow Model Registry для Iris")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()

    result = run_lifecycle_demo(
        model_name=args.model_name, tracking_uri=args.tracking_uri
    )
    print(f"v1: {result['v1']}")
    print(f"v2: {result['v2']}")
    print(f"@champion: {result['first_champion']} -> {result['second_champion']}")


if __name__ == "__main__":
    main()
