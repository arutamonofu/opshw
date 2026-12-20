"""Проверка CUDA runtime/driver и GPU-устройств внутри контейнера (практика 10)."""

import ctypes
import os
import platform

print("Архитектура контейнера:", platform.machine())

checks = [
    ("CUDA runtime (лежит в образе)", "libcudart.so.12"),
    ("CUDA driver (пробрасывается с хоста)", "libcuda.so.1"),
]
for title, lib in checks:
    try:
        ctypes.CDLL(lib)
        print(f"[OK]   {title}: {lib}")
    except OSError:
        print(f"[NO]   {title}: {lib} не найден")

devices = [d for d in os.listdir("/dev") if d.startswith("nvidia")]
print("Устройства /dev/nvidia*:", devices or "нет")
