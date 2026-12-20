"""FastAPI-сервис инференса классификатора Iris (практики 10–12)."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., description="Длина чашелистика (см)")
    sepal_width: float = Field(..., description="Ширина чашелистика (см)")
    petal_length: float = Field(..., description="Длина лепестка (см)")
    petal_width: float = Field(..., description="Ширина лепестка (см)")


class PredictionResponse(BaseModel):
    predicted_class: int
    class_name: str
    probabilities: dict[str, float]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    app_env: str


def load_model_bundle(
    model_dir: str | Path, model_version: str
) -> tuple[Any, dict[str, Any]]:
    """Загружает обученную модель Iris и её метаданные."""
    version_dir = Path(model_dir) / model_version
    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    model = joblib.load(model_path)
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "classes": ["setosa", "versicolor", "virginica"],
    }
    if metadata_path.exists():
        metadata.update(json.loads(metadata_path.read_text(encoding="utf-8")))

    return model, metadata


def create_app(
    *,
    model_dir: str | Path | None = None,
    model_version: str | None = None,
    api_key: str | None = None,
    app_env: str | None = None,
) -> FastAPI:
    """Создаёт экземпляр FastAPI-приложения с ленивой или немедленной загрузкой модели."""
    resolved_dir = str(model_dir or os.getenv("MODEL_DIR", "models"))
    resolved_version = model_version or os.getenv("MODEL_VERSION", "v1")
    resolved_api_key = api_key if api_key is not None else os.getenv("API_KEY", "")
    resolved_env = app_env or os.getenv("APP_ENV", "dev")

    state: dict[str, Any] = {"model": None, "metadata": None}

    def ensure_loaded() -> tuple[Any, dict[str, Any]]:
        if state["model"] is None or state["metadata"] is None:
            model, metadata = load_model_bundle(resolved_dir, resolved_version)
            state["model"] = model
            state["metadata"] = metadata
        return state["model"], state["metadata"]

    def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if resolved_api_key and x_api_key != resolved_api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_loaded()
        yield

    application = FastAPI(
        title="opshw Iris Inference API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        _, metadata = ensure_loaded()
        return HealthResponse(
            status="ok",
            model_version=str(metadata["model_version"]),
            app_env=resolved_env,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def predict(features: IrisFeatures) -> PredictionResponse:
        model, metadata = ensure_loaded()
        classes: list[str] = list(metadata["classes"])
        x = np.array(
            [
                [
                    features.sepal_length,
                    features.sepal_width,
                    features.petal_length,
                    features.petal_width,
                ]
            ],
            dtype=np.float64,
        )
        pred_idx = int(model.predict(x)[0])
        probs = model.predict_proba(x)[0]
        prob_map = {
            name: round(float(p), 4) for name, p in zip(classes, probs, strict=False)
        }
        return PredictionResponse(
            predicted_class=pred_idx,
            class_name=classes[pred_idx],
            probabilities=prob_map,
            model_version=str(metadata["model_version"]),
        )

    return application


app = create_app()


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    uvicorn.run("opshw.api:app", host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    main()
