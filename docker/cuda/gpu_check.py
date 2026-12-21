"""Проверка CUDA runtime/driver и GPU-устройств внутри контейнера (практика 10)."""

import ctypes
import os
import platform

print("Архитектура контейнера:", platform.machine())

checks = [
    # CUDA runtime лежит прямо внутри Docker-образа nvidia/cuda
    ("CUDA runtime (лежит в образе)", "libcudart.so.12"),
    # Драйвер NVIDIA привязан к ядру ОС хоста и должен пробрасываться снаружи
    ("CUDA driver (пробрасывается с хоста)", "libcuda.so.1"),
]
for title, lib in checks:
    try:
        # Пробуем динамически загрузить библиотеку внутри контейнера
        ctypes.CDLL(lib)
        print(f"[OK]   {title}: {lib}")
    except OSError:
        print(f"[NO]   {title}: {lib} не найден")

# Без проброса GPU (--gpus all) список устройств /dev/nvidia* будет пуст
devices = [d for d in os.listdir("/dev") if d.startswith("nvidia")]
print("Устройства /dev/nvidia*:", devices or "нет")
