"""Минимальное Flask-приложение из практики 8 (Docker basics)."""

from __future__ import annotations

import os

from flask import Flask

app = Flask(__name__)


@app.route("/")
def hello() -> str:
    name = os.getenv("NAME", "студенты")
    return f"Привет, {name}! Я работаю внутри контейнера.\n"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
