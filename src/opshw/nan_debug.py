"""Демонстрация поиска и исправления NaN в градиентах PyTorch (практика 7)."""

from __future__ import annotations

import torch


def has_invalid_gradients(param: torch.Tensor) -> bool:
    """Проверяет, содержит ли градиент тензора NaN (не число) или Inf (бесконечность)."""
    if param.grad is None:
        return False
    return bool(torch.isnan(param.grad).any() or torch.isinf(param.grad).any())


def run_unstable_log_step(value: float = 0.0) -> tuple[float, bool]:
    """Воспроизводит проблему с градиентом при логарифме от неположительного числа."""
    # requires_grad=True включает отслеживание операций для вычисления градиента
    x = torch.tensor([value], dtype=torch.float32, requires_grad=True)

    # set_detect_anomaly(True) заставляет PyTorch сразу падать с ошибкой,
    # если при обратном проходе (backward) появляется NaN или Inf
    with torch.autograd.set_detect_anomaly(True):
        y = torch.log(x)  # log(0.0) = -inf, производная ломается
        loss = y.sum()
        try:
            loss.backward()
        except RuntimeError:
            # Аномалия градиента поймана
            return float(loss.item()), True

    return float(loss.item()), has_invalid_gradients(x)


def run_stable_log_step(
    value: float = 0.0, eps: float = 1e-6
) -> tuple[float, float, bool]:
    """Численно устойчивый вариант через clamp_min перед torch.log."""
    x = torch.tensor([value], dtype=torch.float32, requires_grad=True)
    with torch.autograd.set_detect_anomaly(True):
        # clamp_min(eps) заменяет любые значения меньше 1e-6 на 1e-6,
        # поэтому логарифм от нуля больше не берётся
        y = torch.log(x.clamp_min(eps))
        loss = y.sum()
        loss.backward()

    grad_value = float(x.grad.item()) if x.grad is not None else float("nan")
    return float(loss.item()), grad_value, has_invalid_gradients(x)


def main() -> None:
    print("=== Поиск NaN в градиентах PyTorch ===")
    unstable_loss, unstable_has_nan = run_unstable_log_step(0.0)
    print(f"[unstable] loss={unstable_loss}, invalid_grad={unstable_has_nan}")

    stable_loss, stable_grad, stable_has_nan = run_stable_log_step(0.0)
    print(
        f"[stable]   loss={stable_loss:.4f}, grad={stable_grad:.4f}, "
        f"invalid_grad={stable_has_nan}"
    )


if __name__ == "__main__":
    main()
