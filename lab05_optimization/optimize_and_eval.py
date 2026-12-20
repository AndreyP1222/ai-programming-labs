from __future__ import annotations

import json
import time
from pathlib import Path
import tracemalloc

import numpy as np
import onnx
import onnxruntime as ort
import psutil

ROOT = Path(__file__).resolve().parent.parent
MODELS_ONNX = ROOT / "models" / "onnx"
MODELS_QUANT = ROOT / "models" / "onnx_quant"
REPORTS_DIR = ROOT / "reports"


def get_rss_mb() -> float:
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def find_calibration_images(limit: int = 32) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    data_dir = ROOT / "data"
    if not data_dir.exists():
        return []
    files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)[:limit]


def quantize_onnx_dynamic(src: Path, dst: Path) -> bool:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        model = onnx.load(str(src))
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception:
            pass
        quantize_dynamic(
            model_input=model,
            model_output=str(dst),
            weight_type=QuantType.QInt8,
        )
        return dst.exists()
    except Exception as exc:
        print(f'[WARN] ORT dynamic quant failed for {src.name}: {exc}')
        return False


def try_openvino_nncf_int8(src_onnx: Path, dst_dir: Path) -> dict:
    try:
        import nncf
        import openvino as ov
    except Exception as exc:
        return {"available": False, "reason": f"import_failed: {exc}"}

    try:
        core = ov.Core()
        model = core.read_model(str(src_onnx))
        rng = np.random.default_rng(42)

        def transform_fn(data_item):
            return data_item

        calib_data = [rng.standard_normal((1, 3, 224, 224), dtype=np.float32) for _ in range(16)]
        calib_dataset = nncf.Dataset(calib_data, transform_fn)
        quantized_model = nncf.quantize(
            model,
            calib_dataset,
            preset=nncf.QuantizationPreset.PERFORMANCE,
            subset_size=16,
        )
        dst_dir.mkdir(parents=True, exist_ok=True)
        xml_path = dst_dir / f"{src_onnx.stem}_int8.xml"
        ov.save_model(quantized_model, str(xml_path))
        bin_path = xml_path.with_suffix(".bin")
        size_mb = round((xml_path.stat().st_size + (bin_path.stat().st_size if bin_path.exists() else 0)) / (1024 * 1024), 3)
        return {"available": True, "xml_path": str(xml_path.relative_to(ROOT)), "size_mb": size_mb}
    except Exception as exc:
        return {"available": False, "reason": f"quantize_failed: {exc}"}


def benchmark_ort(model_path: Path, warmup: int = 20, runs: int = 200) -> dict:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    input_shape = [d if isinstance(d, int) and d > 0 else 1 for d in sess.get_inputs()[0].shape]
    if len(input_shape) != 4:
        input_shape = [1, 3, 224, 224]

    rng = np.random.default_rng(123)
    x = rng.standard_normal(tuple(input_shape), dtype=np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: x})

    tracemalloc.start()
    rss_before = get_rss_mb()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    _, peak_tracemalloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = get_rss_mb()

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "path": str(model_path.relative_to(ROOT)),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "tracemalloc_peak_mb": round(peak_tracemalloc / (1024 * 1024), 3),
    }


def evaluate_agreement(fp32_path: Path, quant_path: Path, samples: int = 32) -> dict:
    s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s_q = ort.InferenceSession(str(quant_path), providers=["CPUExecutionProvider"])
    in_fp32 = s_fp32.get_inputs()[0].name
    in_q = s_q.get_inputs()[0].name

    rng = np.random.default_rng(7)
    top1_matches = 0
    max_diffs = []
    mean_diffs = []

    for _ in range(samples):
        x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
        y_fp32 = s_fp32.run(None, {in_fp32: x})[0]
        y_q = s_q.run(None, {in_q: x})[0]
        if int(np.argmax(y_fp32)) == int(np.argmax(y_q)):
            top1_matches += 1
        diff = np.abs(y_fp32 - y_q)
        max_diffs.append(float(diff.max()))
        mean_diffs.append(float(diff.mean()))

    return {
        "samples": samples,
        "top1_agreement": round(top1_matches / samples, 4),
        "mean_abs_diff": round(float(np.mean(mean_diffs)), 6),
        "max_abs_diff": round(float(np.max(max_diffs)), 6),
    }


def main() -> None:
    calib_imgs = find_calibration_images()
    devices = {"cpu": True, "gpu": False, "npu": False}
    results = {
        "hardware": devices,
        "calibration_images_found": len(calib_imgs),
        "models": {},
    }

    archs = ["weather_cnn", "mobilenet_v3_small"]
    for arch in archs:
        fp32_path = MODELS_ONNX / f"{arch}.onnx"
        if not fp32_path.exists():
            results["models"][arch] = {"error": f"missing {fp32_path}"}
            continue

        quant_path = MODELS_QUANT / f"{arch}_int8_dyn.onnx"
        quant_ok = quantize_onnx_dynamic(fp32_path, quant_path)
        ov_nncf = try_openvino_nncf_int8(fp32_path, ROOT / "models" / "openvino_int8")

        fp32_bench = benchmark_ort(fp32_path)
        entry = {
            "fp32_ort": fp32_bench,
            "openvino_nncf_int8": ov_nncf,
        }
        if quant_ok:
            q_bench = benchmark_ort(quant_path)
            agreement = evaluate_agreement(fp32_path, quant_path)
            entry["quant_ort_dynamic_int8"] = q_bench
            entry["agreement_vs_fp32"] = agreement
            entry["speedup_fps"] = round(q_bench["fps"] / fp32_bench["fps"], 2) if fp32_bench["fps"] else 0.0
            entry["size_ratio"] = round(q_bench["size_mb"] / fp32_bench["size_mb"], 2) if fp32_bench["size_mb"] else 0.0
        results["models"][arch] = entry

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = REPORTS_DIR / "lab05_optimization.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
