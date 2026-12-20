"""Экспорт PyTorch-моделей в формат ONNX и пример инференса через ONNX Runtime."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from opshw.torch_model import DeepMLP


def build_model_and_example(arch: str = "mlp") -> tuple[torch.nn.Module, torch.Tensor]:
    """Создаёт PyTorch-модель и пример входного тензора для экспорта."""
    if arch == "mlp":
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

    if arch == "mobilenet":
        try:
            from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
        except ImportError as exc:
            raise ImportError(
                "Для экспорта MobileNetV2 установите опциональную группу: "
                "uv sync --extra onnx"
            ) from exc

        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        model.eval()
        example_input = torch.rand(1, 3, 224, 224)
        return model, example_input

    raise ValueError(f"Неизвестная архитектура: {arch}. Допустимо: 'mlp', 'mobilenet'.")


def export_to_onnx(
    output_path: str | Path = "artifacts/model.onnx",
    arch: str = "mlp",
) -> Path:
    """Экспортирует модель в единый файл `.onnx` без внешних весов."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    model, example_input = build_model_and_example(arch=arch)
    input_name = "image" if arch == "mobilenet" else "features"
    output_name = "scores"

    try:
        torch.onnx.export(
            model,
            (example_input,),
            str(target),
            input_names=[input_name],
            output_names=[output_name],
            external_data=False,
        )
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Для экспорта в ONNX установите опциональную группу: uv sync --extra onnx"
        ) from exc

    return target


def run_onnx_inference(onnx_path: str | Path, input_array: np.ndarray) -> np.ndarray:
    """Выполняет инференс ONNX-модели через onnxruntime."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "Для ONNX-инференса установите опциональную группу: uv sync --extra onnx"
        ) from exc

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_array.astype(np.float32)})
    return np.asarray(outputs[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт PyTorch-модели в ONNX")
    parser.add_argument(
        "--arch",
        choices=["mlp", "mobilenet"],
        default="mlp",
        help="Архитектура для экспорта (по умолчанию: mlp)",
    )
    parser.add_argument(
        "--output",
        default="artifacts/model.onnx",
        help="Путь к выходному .onnx файлу",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Выполнить тестовый инференс через onnxruntime",
    )
    args = parser.parse_args()

    onnx_file = export_to_onnx(output_path=args.output, arch=args.arch)
    print(f"Saved ONNX model: {onnx_file}")

    if args.verify:
        _, example = build_model_and_example(arch=args.arch)
        preds = run_onnx_inference(onnx_file, example.numpy())
        print(f"ONNX inference output shape: {preds.shape}")


if __name__ == "__main__":
    main()
