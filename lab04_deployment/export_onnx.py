from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_weather_cnn_class():
    model_file = PROJECT_ROOT / "lab02_cnn" / "model.py"
    spec = importlib.util.spec_from_file_location("lab02_model", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не вдалося завантажити {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WeatherCNN


WeatherCNN = _load_weather_cnn_class()


def load_pytorch_model(arch: str, ckpt_path: Path) -> Tuple[torch.nn.Module, list[str]]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]

    if arch == "weather_cnn":
        model = WeatherCNN(num_classes=len(classes))
    elif arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, len(classes))
    else:
        raise ValueError(f"Невідома архітектура: {arch}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes


def export_one(arch: str, ckpt_path: Path, out_path: Path, opset: int = 17) -> None:
    model, classes = load_pytorch_model(arch, ckpt_path)
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    with torch.no_grad():
        pt_out = model(dummy).numpy()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] {arch} -> {out_path} ({size_mb:.2f} MB, classes={len(classes)})")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"     Max abs diff (PyTorch vs ONNXRuntime): {max_diff:.6e}")
    except ImportError:
        print("     [WARN] onnxruntime не встановлено — перевірку еквівалентності пропущено.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4: Export models to ONNX")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    models_dir = PROJECT_ROOT / "models"
    onnx_dir = models_dir / "onnx"

    targets = [
        ("weather_cnn", models_dir / "lab02_best_cnn.pt", onnx_dir / "weather_cnn.onnx"),
        (
            "mobilenet_v3_small",
            models_dir / "lab03_mobilenetv3_best.pt",
            onnx_dir / "mobilenet_v3_small.onnx",
        ),
    ]

    for arch, ckpt, out in targets:
        if ckpt.exists():
            export_one(arch, ckpt, out, opset=args.opset)
        else:
            print(f"[SKIP] Не знайдено чекпойнт: {ckpt}")


if __name__ == "__main__":
    main()
