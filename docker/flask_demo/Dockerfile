FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
RUN uv pip install --system --no-cache "flask==3.1.3"
COPY app.py .

ENV NAME=студенты
EXPOSE 8000

CMD ["python", "app.py"]
