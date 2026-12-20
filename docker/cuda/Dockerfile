FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.12

WORKDIR /app
COPY gpu_check.py .
CMD ["uv", "run", "--python", "3.12", "gpu_check.py"]
