import math

from opshw.nan_debug import run_stable_log_step, run_unstable_log_step


def test_unstable_log_detects_invalid_gradient() -> None:
    _, has_invalid = run_unstable_log_step(0.0)
    assert has_invalid is True


def test_stable_log_produces_finite_gradient() -> None:
    loss, grad, has_invalid = run_stable_log_step(0.0, eps=1e-6)
    assert has_invalid is False
    assert math.isfinite(loss)
    assert math.isfinite(grad)
    assert grad >= 0.0
