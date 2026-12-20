# opshw

Учебный MLOps-репозиторий: пайплайн данных и экспериментов (DVC + MLflow + MinIO), отладка и профилирование PyTorch, экспорт ONNX, контейнеризация, деплой в Kubernetes/Helm, CI/CD и оркестрация в Airflow.

## Быстрый старт

```bash
uv sync --all-groups
uv run ruff check
uv run ruff format --check
uv run pytest
```

## Инфраструктура (MinIO + MLflow)

```bash
docker compose up -d
```

- MLflow UI: http://localhost:5000
- MinIO Console: http://localhost:9001 (`minioadmin` / `minioadmin`)
- Конфигурация окружения: `.env.example`

## Данные, эксперименты и реестр моделей

```bash
# DVC-пайплайн (prepare → train → evaluate)
uv run dvc repro
uv run dvc exp run -S train.learning_rate=0.002
uv run dvc exp show
uv run dvc push

# MLflow Model Registry (Iris, переключение алиаса @champion)
uv run opshw-registry --tracking-uri http://localhost:5000
```

## PyTorch: отладка, профилирование и ONNX

```bash
uv run opshw-debug
uv run opshw-nan-debug
uv run opshw-profile --output-trace artifacts/profiler_trace.json
uv run opshw-onnx --arch mlp --output artifacts/model.onnx
```

Экспорт MobileNetV2 и инференс через `onnxruntime` требуют опциональной группы: `uv sync --extra onnx`.

## Обучение и инференс Iris API

```bash
# Локально
uv run opshw-iris-train --models-dir models --version v1
uv run opshw-serve

# Docker Compose (iris-train → volume → iris-api)
docker compose -f docker/docker-compose.ml.yml up --build
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Вспомогательные образы в `docker/`: `flask_demo/`, `nginx/` (`docker-compose.nginx.yml`), `cuda/`.

## Kubernetes и Helm

Манифесты (`k8s/`): `Namespace`, `ConfigMap`, `Secret` (dev-шаблон), `PersistentVolumeClaim`, `Job`, `Deployment`, `Service`.

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
kubectl -n opshw get pods,svc,cm,secret,pvc
```

Helm-чарт (`helm/iris-api/`):

```bash
helm lint helm/iris-api
helm upgrade --install iris-api helm/iris-api -n opshw --create-namespace
```

## Оркестрация (Airflow)

DAG `iris_mlops_pipeline` (`dags/iris_mlops_dag.py`): `prepare_and_validate_data` → `train_iris_model` → `evaluate_and_register_model` → `notify_complete`.

```bash
docker compose -f docker/docker-compose.airflow.yml up -d
```

UI: http://localhost:8085.

## CI/CD

- GitHub Actions: `.github/workflows/ci.yml` (`lint`, `smoke-tests`, `full-test-suite`).
- GitLab CI: `.gitlab-ci.yml` (`lint`, `test`, `validate`, `build`).
