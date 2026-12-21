import torch

from opshw.onnx_export import build_model_and_example


def test_build_mlp_model_and_example() -> None:
    model, example = build_model_and_example()
    assert isinstance(example, torch.Tensor)
    assert tuple(example.shape) == (1, 4)
    with torch.no_grad():
        out = model(example)
    assert tuple(out.shape) == (1, 3)
