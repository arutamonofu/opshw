# Базовый лёгкий Linux-образ с Python 3.12
FROM python:3.12-slim

# Копируем быстрый пакетный менеджер uv из его официального образа
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
# Ставим Flask в системный Python без кэша, чтобы образ был меньше
RUN uv pip install --system --no-cache "flask==3.1.3"
COPY app.py .

# Значение по умолчанию (можно переопределить через -e NAME=... при docker run)
ENV NAME=студенты
EXPOSE 8000

# Команда, которая запускается при старте контейнера
CMD ["python", "app.py"]
