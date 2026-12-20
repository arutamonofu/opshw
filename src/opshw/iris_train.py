"""Обучение классификатора Iris и сохранение версионированных артефактов (практика 10)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def train_iris(
    *,
    models_dir: str | Path = "models",
    model_version: str = "v1",
    c_value: float = 1.0,
    max_iter: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Обучает LogisticRegression на Iris и сохраняет модель и метаданные."""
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
    accuracy = float(accuracy_score(y_test, model.predict(x_test)))

    out_dir = Path(models_dir) / model_version
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "model.joblib"
    metadata_path = out_dir / "metadata.json"

    joblib.dump(model, model_path)
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "model_type": "LogisticRegression",
        "accuracy": round(accuracy, 4),
        "classes": list(iris.target_names),
        "features": list(iris.feature_names),
        "params": {"C": c_value, "max_iter": max_iter, "random_state": random_state},
        "trained_at": datetime.now(UTC).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение классификатора Iris")
    parser.add_argument("--models-dir", default=os.getenv("MODEL_DIR", "models"))
    parser.add_argument("--version", default=os.getenv("MODEL_VERSION", "v1"))
    parser.add_argument("--c-value", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    result = train_iris(
        models_dir=args.models_dir,
        model_version=args.version,
        c_value=args.c_value,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )
    meta = result["metadata"]
    print(
        f"Saved Iris model {meta['model_version']} "
        f"(accuracy={meta['accuracy']:.4f}) -> {result['model_path']}"
    )


if __name__ == "__main__":
    main()
