"""Минимальное Flask-приложение из практики 8 (Docker basics)."""

from __future__ import annotations

import os

from flask import Flask

app = Flask(__name__)


@app.route("/")
def hello() -> str:
    # Читаем имя из переменной окружения NAME; если не задана — подставляем "студенты"
    name = os.getenv("NAME", "студенты")
    return f"Привет, {name}! Я работаю внутри контейнера.\n"


if __name__ == "__main__":
    # host="0.0.0.0" обязателен в Docker, чтобы сервер был доступен снаружи контейнера
    app.run(host="0.0.0.0", port=8000)
