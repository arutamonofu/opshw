"""Apache Airflow DAG для сквозного MLOps-пайплайна классификатора Iris (практика 15)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from sklearn.datasets import load_iris

from opshw.iris_train import train_iris

logger = logging.getLogger(__name__)

# Минимально допустимая точность (quality gate): модель хуже порога не идёт дальше
ACCURACY_THRESHOLD = 0.9


def prepare_and_validate_data() -> dict[str, Any]:
    """Шаг 1: проверяет форму датасета Iris (ожидаем непустой набор с 4 признаками)."""
    iris = load_iris()
    n_samples, n_features = iris.data.shape
    if n_samples == 0 or n_features != 4:
        raise ValueError(f"Неожиданная форма Iris: {iris.data.shape}")
    return {"n_samples": int(n_samples), "n_features": int(n_features)}


def train_iris_model(
    models_dir: str = "models",
    model_version: str = "v1",
) -> dict[str, Any]:
    """Шаг 2: обучает модель Iris и сохраняет её артефакты на диск."""
    return train_iris(models_dir=models_dir, model_version=model_version)


def evaluate_and_register_model(
    train_result: dict[str, Any],
    threshold: float = ACCURACY_THRESHOLD,
) -> dict[str, Any]:
    """Шаг 3 (quality gate): проверяет порог качества перед продвижением модели."""
    accuracy = float(train_result["metadata"]["accuracy"])
    promoted = accuracy >= threshold
    if not promoted:
        # Намеренно роняем задачу, чтобы плохая модель не попала в продакшен
        raise ValueError(
            f"Accuracy {accuracy:.4f} ниже минимального порога {threshold:.4f}"
        )
    return {
        "model_version": train_result["metadata"]["model_version"],
        "accuracy": accuracy,
        "promoted": promoted,
    }


def notify_complete(eval_result: dict[str, Any]) -> str:
    """Шаг 4: логирует итоговое сообщение об успешном завершении пайплайна."""
    message = (
        f"Iris pipeline complete: version={eval_result['model_version']}, "
        f"accuracy={eval_result['accuracy']:.4f}, promoted={eval_result['promoted']}"
    )
    logger.info(message)
    return message


try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator

    with DAG(
        dag_id="iris_mlops_pipeline",
        description="Сквозное обучение, валидация и регистрация модели Iris",
        start_date=datetime(2026, 1, 1),
        schedule="@daily",  # запускать пайплайн раз в день
        catchup=False,  # не догонять все пропущенные дни начиная с start_date
        tags=["mlops", "iris"],
    ) as dag:
        t_prepare = PythonOperator(
            task_id="prepare_and_validate_data",
            python_callable=prepare_and_validate_data,
        )
        t_train = PythonOperator(
            task_id="train_iris_model",
            python_callable=train_iris_model,
        )

        # xcom_pull забирает небольшой словарь, который вернула предыдущая задача
        def _evaluate(**context: Any) -> dict[str, Any]:
            ti = context["ti"]
            train_res = ti.xcom_pull(task_ids="train_iris_model")
            return evaluate_and_register_model(train_res)

        t_evaluate = PythonOperator(
            task_id="evaluate_and_register_model",
            python_callable=_evaluate,
        )

        def _notify(**context: Any) -> str:
            ti = context["ti"]
            eval_res = ti.xcom_pull(task_ids="evaluate_and_register_model")
            return notify_complete(eval_res)

        t_notify = PythonOperator(
            task_id="notify_complete",
            python_callable=_notify,
        )

        # Порядок выполнения задач в DAG: prepare -> train -> evaluate -> notify
        t_prepare >> t_train >> t_evaluate >> t_notify
except ImportError:
    # Позволяет импортировать и тестировать функции выше через pytest без установленного Airflow
    dag = None
