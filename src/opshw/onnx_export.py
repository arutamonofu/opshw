"""Экспорт PyTorch-модели DeepMLP в формат ONNX."""

import argparse
from pathlib import Path

import torch

from opshw.torch_model import DeepMLP


def build_model_and_example():
    """Создаёт учебную модель и пример входного тензора."""
    model = DeepMLP(
        input_dim=4,
        hidden_dim=16,
        output_dim=3,
        num_layers=2,
        activation="relu",
    )
    model.eval()
    example_input = torch.randn(1, 4)
    return model, example_input


def export_to_onnx(output_path="artifacts/model.onnx"):
    """Экспортирует модель в файл .onnx."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    model, example_input = build_model_and_example()
    torch.onnx.export(
        model,
        (example_input,),
        str(target),
        input_names=["features"],
        output_names=["scores"],
        external_data=False,
    )
    return target


def main():
    parser = argparse.ArgumentParser(description="Экспорт PyTorch-модели в ONNX")
    parser.add_argument("--output", default="artifacts/model.onnx")
    args = parser.parse_args()

    onnx_file = export_to_onnx(args.output)
    print(f"Saved ONNX model: {onnx_file}")


if __name__ == "__main__":
    main()
