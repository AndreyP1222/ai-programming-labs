from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from export_onnx import PROJECT_ROOT, load_pytorch_model


def bench_callable(fn: Callable[[np.ndarray], np.ndarray], runs: int = 200, warmup: int = 20) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    sample = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)

    for _ in range(warmup):
        _ = fn(sample)

    times_ms: List[float] = []
    for _ in range(runs):
        x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
        t0 = time.perf_counter()
        _ = fn(x)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    onnx_dir = models_dir / "onnx"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("weather_cnn", models_dir / "lab02_best_cnn.pt", onnx_dir / "weather_cnn.onnx"),
        (
            "mobilenet_v3_small",
            models_dir / "lab03_mobilenetv3_best.pt",
            onnx_dir / "mobilenet_v3_small.onnx",
        ),
    ]

    results = []

    for arch, ckpt_path, onnx_path in specs:
        if not ckpt_path.exists() or not onnx_path.exists():
            continue

        model, _ = load_pytorch_model(arch, ckpt_path)
        with torch.no_grad():
            pt_stats = bench_callable(lambda x, m=model: m(torch.from_numpy(x)).numpy())
        results.append({"arch": arch, "runtime": "pytorch_cpu", **pt_stats})

        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_stats = bench_callable(lambda x, s=sess: s.run(["logits"], {"input": x})[0])
            results.append({"arch": arch, "runtime": "onnxruntime_cpu", **ort_stats})
        except ImportError:
            pass

        try:
            import openvino as ov

            core = ov.Core()
            compiled = core.compile_model(str(onnx_path), "CPU")
            infer_req = compiled.create_infer_request()

            def run_ov(x: np.ndarray, req=infer_req) -> np.ndarray:
                out = req.infer({0: x})
                return next(iter(out.values()))

            ov_stats = bench_callable(run_ov)
            results.append({"arch": arch, "runtime": "openvino_cpu", **ov_stats})
        except ImportError:
            pass

    print("\n=== LAB 4 RUNTIME BENCHMARK (CPU, warmup=20, runs=200) ===")
    for r in results:
        print(
            f"{r['arch']:18s} | {r['runtime']:15s} | "
            f"mean={r['mean_ms']:6.3f} ms | p95={r['p95_ms']:6.3f} ms | FPS={r['fps']:6.2f}"
        )

    out_json = reports_dir / "lab04_benchmark.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено: {out_json}")


if __name__ == "__main__":
    main()
