"""Обучение классификатора Iris и сохранение модели на диск."""

import argparse
import json
import os
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def train_iris(
    models_dir="models",
    model_version="v1",
    c_value=1.0,
    max_iter=200,
    random_state=42,
):
    """Обучает LogisticRegression на Iris и сохраняет model.joblib и metadata.json."""
    # Загружаем встроенный датасет Iris и делим на train (80%) и test (20%)
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=random_state,
        stratify=iris.target,  # равные доли всех 3 классов в train и test
    )

    # Обучаем модель и считаем долю правильных ответов (accuracy) на тесте
    model = LogisticRegression(C=c_value, max_iter=max_iter, random_state=random_state)
    model.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(x_test)))

    # Создаём каталог версии модели (например, models/v1/)
    out_dir = Path(models_dir) / model_version
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.joblib"
    metadata_path = out_dir / "metadata.json"

    # Сохраняем саму модель (бинарник joblib) и её описание (metadata.json)
    joblib.dump(model, model_path)
    metadata = {
        "model_version": model_version,
        "accuracy": round(accuracy, 4),
        "classes": list(iris.target_names),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description="Обучение классификатора Iris")
    # Папку и версию можно передать флагом или через переменные окружения (удобно в Docker/K8s)
    parser.add_argument("--models-dir", default=os.getenv("MODEL_DIR", "models"))
    parser.add_argument("--version", default=os.getenv("MODEL_VERSION", "v1"))
    args = parser.parse_args()

    result = train_iris(models_dir=args.models_dir, model_version=args.version)
    meta = result["metadata"]
    print(f"Saved Iris {meta['model_version']} (accuracy={meta['accuracy']:.4f})")


if __name__ == "__main__":
    main()
