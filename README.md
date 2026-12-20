# opshw — MLOps Basics

Учебный репозиторий по дисциплине MLOps Basics: DVC-пайплайны, трекинг в MLflow, инфраструктура на Docker Compose, отладка и профилирование моделей на PyTorch.

## Установка и запуск тестов

```bash
uv sync --all-groups
uv run ruff check
uv run pytest
```

## Инфраструктура (Docker Compose)

Запуск MinIO (S3 хранилище) и MLflow Tracking Server:

```bash
docker compose up -d
```

- MinIO Console: http://localhost:9001 (minioadmin / minioadmin)
- MLflow Tracking: http://localhost:5000
- Переменные окружения: см. `.env.example`

## DVC Пайплайн и эксперименты

Пайплайн описан в `dvc.yaml` и конфигурируется через `params.yaml`:
- `prepare`: подготовка train/test выборок в `data/prepared/`.
- `train`: обучение модели, сохранение в `models/model.json`, логирование в MLflow (с сохранением `git.commit` и `dvc.data_hash`).
- `evaluate`: расчет метрик в `metrics.json`.

```bash
# Воспроизведение пайплайна
uv run dvc repro

# Запуск изолированного эксперимента с новыми гиперпараметрами
uv run dvc exp run -S train.learning_rate=0.002

# Сравнение экспериментов
uv run dvc exp show

# Применение лучшего эксперимента
uv run dvc exp apply <exp_id>

# Синхронизация данных с MinIO S3
uv run dvc push
uv run dvc pull
```

## Отладка PyTorch (Debugging)

Инструменты отладки реализованы в `opshw.debugging`:
- Расчет норм градиентов по слоям (анализ затухания градиентов в Sigmoid vs ReLU).
- Детекция аномалий градиентов (`torch.autograd.set_detect_anomaly`).
- Верификация градиентов через `torch.autograd.gradcheck`.
- Точки останова `breakpoint()` с возможностью отключения через `export PYTHONBREAKPOINT=0`.

Запуск демонстрации отладки:
```bash
uv run opshw-debug
```

## Профилирование PyTorch (Profiler & Perfetto)

Изолированный Debug Runner на базе `torch.profiler` (`opshw.profiler`):
- Расписание сбора метрик: `wait=1`, `warmup=1`, `active=3`, вызов `prof.step()`.
- Профилирование процессорного времени (`CPU total`) и выявление узкого места загрузки батчей DataLoader.
- Профилирование памяти тензоров (`profile_memory=True`).
- Экспорт трассировки событий в Chrome Trace JSON для анализа в Perfetto UI (https://ui.perfetto.dev) или `chrome://tracing`.

Запуск профилировщика:
```bash
uv run opshw-profile --output-trace artifacts/profiler_trace.json
```

## Практика 7: ONNX, отладка NaN и MLflow Model Registry

- Экспорт PyTorch-модели в ONNX (опционально `mobilenet` через `uv sync --extra onnx`):
  ```bash
  uv run opshw-onnx --arch mlp --output artifacts/model.onnx
  ```
- Демонстрация детекции `NaN` в градиентах (`torch.autograd.set_detect_anomaly`) и исправления через `clamp_min`:
  ```bash
  uv run opshw-nan-debug
  ```
- Жизненный цикл классификатора Iris в MLflow Model Registry (регистрация двух версий и переключение алиаса `@champion`):
  ```bash
  uv run opshw-registry --tracking-uri http://localhost:5000
  ```

## Практика 8: Docker (Flask и Nginx)

- Flask-приложение в контейнере (`docker/flask_demo/`):
  ```bash
  docker build -t opshw-flask-demo:local docker/flask_demo
  docker run --rm -p 8000:8000 -e NAME=MLOps opshw-flask-demo:local
  ```
- Nginx с кастомной страницей, `/health` и именованным томом для логов:
  ```bash
  docker compose -f docker/docker-compose.nginx.yml up -d
  ```

## Практика 10: Docker в ML (CUDA check, обучение и FastAPI)

- Проверка CUDA runtime/driver в контейнере:
  ```bash
  docker build -t opshw-cuda-check:local docker/cuda
  docker run --rm opshw-cuda-check:local
  ```
- Локальное обучение Iris и запуск FastAPI-сервиса:
  ```bash
  uv run opshw-iris-train --models-dir models --version v1
  uv run opshw-serve
  ```
- Сквозной стек в Docker Compose (`iris-train` → volume → `iris-api`):
  ```bash
  docker compose -f docker/docker-compose.ml.yml up --build
  curl http://localhost:8000/health
  curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
  ```

## Практики 11–12: Kubernetes + ConfigMap и Secret

Манифесты находятся в `k8s/` (`Namespace`, `ConfigMap`, `Secret`, `PersistentVolumeClaim`, `Job`, `Deployment`, `Service`):
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
kubectl -n opshw get pods,svc,cm,secret,pvc
```
> Файл `k8s/secret.yaml` содержит учебные placeholder-значения. Не храните реальные секреты в git.

## Практика 13: GitLab CI/CD

Пайплайн описан в `.gitlab-ci.yml` (стадии: `lint`, `test`, `validate`, `build`), при этом существующий GitHub Actions workflow (`.github/workflows/ci.yml`) сохранён.

## Практика 14: Helm-чарт

Чарт для `iris-api` находится в `helm/iris-api/`:
```bash
helm lint helm/iris-api
helm template iris-api helm/iris-api
helm upgrade --install iris-api helm/iris-api -n opshw --create-namespace
```

## Практика 15: Apache Airflow DAG

DAG `iris_mlops_pipeline` расположен в `dags/iris_mlops_dag.py` (`prepare_and_validate_data` → `train_iris_model` → `evaluate_and_register_model` → `notify_complete`):
```bash
docker compose -f docker/docker-compose.airflow.yml up -d
```
После запуска Airflow UI доступен на http://localhost:8085.
