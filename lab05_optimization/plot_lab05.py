from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def plot_pipeline(profile_path: Path) -> Path | None:
    if not profile_path.exists():
        return None
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if not data:
        return None

    labels = [Path(item["model"]).stem for item in data]
    pre = [item["stages"]["preprocess_ms"] for item in data]
    inf = [item["stages"]["inference_ms"] for item in data]
    post = [item["stages"]["postprocess_ms"] for item in data]
    fps = [item["stages"]["e2e_fps"] for item in data]

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    ax1.bar(x, pre, label="Preprocess", color="#3B82F6")
    ax1.bar(x, inf, bottom=pre, label="Inference", color="#EF4444")
    bottoms = [p + i for p, i in zip(pre, inf)]
    ax1.bar(x, post, bottom=bottoms, label="Postprocess", color="#10B981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Час (ms)")
    ax1.set_title("Складові end-to-end latency")
    ax1.legend()
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    bars = ax2.bar(x, fps, color="#6366F1")
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h * 1.03, f"{h:.1f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("FPS")
    ax2.set_title("Продуктивність конвеєра (E2E FPS)")
    ax2.set_ylim(0, max(fps) * 1.18 if fps else 1)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = REPORTS / "lab05_pipeline_profile.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_optimization(opt_path: Path) -> Path | None:
    if not opt_path.exists():
        return None
    data = json.loads(opt_path.read_text(encoding="utf-8"))
    models = data.get("models", {})

    names, fp32_fps, q_fps, fp32_sz, q_sz = [], [], [], [], []
    for arch, info in models.items():
        fp32 = info.get("fp32_ort")
        quant = info.get("quant_ort_dynamic_int8")
        if fp32 and quant:
            names.append(arch)
            fp32_fps.append(fp32["fps"])
            q_fps.append(quant["fps"])
            fp32_sz.append(fp32["size_mb"])
            q_sz.append(quant["size_mb"])

    if not names:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)
    fig.patch.set_facecolor("white")

    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w / 2, fp32_fps, w, label="FP32 ORT", color="#2563EB")
    ax1.bar(x + w / 2, q_fps, w, label="INT8 Dyn ORT", color="#F59E0B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("FPS")
    ax1.set_title("FPS: FP32 vs INT8")
    ax1.legend()
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x - w / 2, fp32_sz, w, label="FP32 (MB)", color="#2563EB")
    ax2.bar(x + w / 2, q_sz, w, label="INT8 (MB)", color="#10B981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Розмір (MB)")
    ax2.set_title("Розмір моделі: FP32 vs INT8")
    ax2.legend()
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = REPORTS / "lab05_optimization_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p1 = plot_pipeline(REPORTS / "lab05_pipeline_profile.json")
    p2 = plot_optimization(REPORTS / "lab05_optimization.json")
    print("Pipeline chart:", p1)
    print("Optimization chart:", p2)


if __name__ == "__main__":
    main()
