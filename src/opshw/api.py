"""FastAPI-сервис для предсказания класса цветка Iris."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Iris API")

# Кэшируем загруженную модель в памяти, чтобы не читать диск на каждый запрос
MODEL = None
METADATA = None


class IrisFeatures(BaseModel):
    """Входная схема JSON: Pydantic сам проверит наличие всех 4 чисел."""

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


def load_model(model_dir: str | None = None, model_version: str | None = None):
    """Загружает обученную модель и её metadata.json с диска."""
    global MODEL, METADATA

    # Настройки берём из аргументов или переменных окружения (MODEL_DIR, MODEL_VERSION)
    base_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))
    version = model_version or os.getenv("MODEL_VERSION", "v1")

    version_dir = base_dir / version
    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    MODEL = joblib.load(model_path)
    METADATA = {
        "model_version": version,
        "classes": ["setosa", "versicolor", "virginica"],
    }
    if metadata_path.exists():
        METADATA.update(json.loads(metadata_path.read_text(encoding="utf-8")))

    return MODEL, METADATA


@app.get("/health")
def health():
    """Проверка, что сервис жив и какую версию модели он обслуживает."""
    if MODEL is None:
        load_model()
    return {
        "status": "ok",
        "model_version": METADATA["model_version"],
        "app_env": os.getenv("APP_ENV", "dev"),
    }


@app.post("/predict")
def predict(features: IrisFeatures):
    """Принимает 4 признака цветка и возвращает предсказанный класс и вероятности."""
    if MODEL is None:
        load_model()

    classes = METADATA["classes"]
    # scikit-learn ожидает двумерный массив формы (1, 4): один объект, 4 признака
    x = np.array(
        [
            [
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width,
            ]
        ]
    )
    pred_idx = int(MODEL.predict(x)[0])
    probs = MODEL.predict_proba(x)[0]

    return {
        "predicted_class": pred_idx,
        "class_name": classes[pred_idx],
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(classes, probs, strict=False)
        },
        "model_version": METADATA["model_version"],
    }


def main():
    # host="0.0.0.0" нужен, чтобы сервер принимал запросы снаружи Docker-контейнера
    uvicorn.run(
        "opshw.api:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
