from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent


def load_exporter():
    spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "lab04_deployment" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ensure_dynamic_onnx(exp, arch: str, ckpt_path: Path, onnx_path: Path, opset: int = 17) -> None:
    model, _ = exp.load_pytorch_model(arch, ckpt_path)
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mobilenet_v3_small", choices=["weather_cnn", "mobilenet_v3_small"])
    parser.add_argument("--reexport-dynamic", action="store_true")
    parser.add_argument("--out", default="reports/lab04_equivalence.png")
    args = parser.parse_args()

    exp = load_exporter()
    ckpt = ROOT / "models" / ("lab02_best_cnn.pt" if args.arch == "weather_cnn" else "lab03_mobilenetv3_best.pt")
    onnx_path = ROOT / "models" / "onnx" / f"{args.arch}.onnx"

    if args.reexport_dynamic or not onnx_path.exists():
        ensure_dynamic_onnx(exp, args.arch, ckpt, onnx_path)

    model, _ = exp.load_pytorch_model(args.arch, ckpt)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    batches = [1, 4, 16]
    max_diffs, mean_diffs = [], []
    rng = np.random.default_rng(42)

    for b in batches:
        b_max, b_mean = [], []
        for _ in range(5):
            x = rng.standard_normal((b, 3, 224, 224), dtype=np.float32)
            with torch.no_grad():
                pt_out = model(torch.from_numpy(x)).numpy()
            try:
                ort_out = sess.run(["logits"], {"input": x})[0]
            except Exception:
                raise RuntimeError("ONNX має статичний батч. Запусти з прапорцем --reexport-dynamic.")
            diff = np.abs(pt_out - ort_out)
            b_max.append(float(diff.max()))
            b_mean.append(float(diff.mean()))
        max_diffs.append(float(np.mean(b_max)))
        mean_diffs.append(float(np.mean(b_mean)))

    # Набір залишків для гістограми (8 прогонів по B=16 -> 320 значень)
    hist_chunks = []
    for _ in range(8):
        x = rng.standard_normal((16, 3, 224, 224), dtype=np.float32)
        with torch.no_grad():
            pt_out = model(torch.from_numpy(x)).numpy()
        ort_out = sess.run(["logits"], {"input": x})[0]
        hist_chunks.append(np.abs(pt_out - ort_out).ravel())
    hist_err = np.concatenate(hist_chunks)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Перевірка чисельної еквівалентності: PyTorch vs ONNX Runtime ({args.arch})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Лівий графік: гістограма
    ax1.hist(hist_err, bins=24, color="#3B6EBF", edgecolor="#1F3A60", linewidth=0.7, alpha=0.92)
    ax1.set_title("Розподіл абсолютних похибок (Batch=16, 8 прогонів)", fontsize=10.5, pad=10)
    ax1.set_xlabel("Абсолютна похибка |PyTorch - ORT|")
    ax1.set_ylabel("Кількість значень")
    ax1.ticklabel_format(axis="x", style="sci", scilimits=(-7, -7))
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    # Правий графік: порівняння за розміром батчу
    x_idx = np.arange(len(batches))
    width = 0.34
    bars_max = ax2.bar(x_idx - width / 2 - 0.02, max_diffs, width, label="Max Abs Diff", color="#D9485F", edgecolor="#8F2436", linewidth=0.6)
    bars_mean = ax2.bar(x_idx + width / 2 + 0.02, mean_diffs, width, label="Mean Abs Diff", color="#16A37F", edgecolor="#0D6B53", linewidth=0.6)

    for bar in list(bars_max) + list(bars_mean):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.03,
            f"{h:.2e}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )

    top_val = max(max_diffs) * 1.22
    ax2.set_ylim(0, top_val)
    ax2.set_title("Похибка за розміром батчу (float32)", fontsize=10.5, pad=10)
    ax2.set_xlabel("Розмір батчу")
    ax2.set_ylabel("Абсолютна похибка")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"B={b}" for b in batches])
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(-7, -7))
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
