from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_frames(count: int = 100) -> list[np.ndarray]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    data_dir = ROOT / "data"
    files = [f for f in data_dir.rglob("*") if f.is_file() and f.suffix.lower() in exts] if data_dir.exists() else []
    frames: list[np.ndarray] = []
    if files:
        pool = files[:min(len(files), 32)]
        decoded = [img for f in pool if (img := imread_unicode(f)) is not None]
        if decoded:
            frames = [decoded[i % len(decoded)] for i in range(count)]
    if not frames:
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(count)]
    return frames


def preprocess_bgr(frame: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (resized - mean) / std
    chw = np.transpose(norm, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def postprocess_logits(logits: np.ndarray) -> tuple[int, float]:
    exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    cls_id = int(np.argmax(probs[0]))
    conf = float(probs[0, cls_id])
    return cls_id, conf


def profile_pipeline(model_rel: str, frames_count: int = 100, warmup: int = 10) -> dict:
    model_path = ROOT / model_rel
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    frames = load_frames(frames_count)
    for f in frames[:warmup]:
        x = preprocess_bgr(f)
        out = sess.run(None, {input_name: x})[0]
        postprocess_logits(out)

    t_pre, t_inf, t_post, t_total = [], [], [], []
    last_pred = (0, 0.0)

    for frame in frames:
        t0 = time.perf_counter()
        x = preprocess_bgr(frame)
        t1 = time.perf_counter()
        logits = sess.run(None, {input_name: x})[0]
        t2 = time.perf_counter()
        last_pred = postprocess_logits(logits)
        t3 = time.perf_counter()

        t_pre.append((t1 - t0) * 1000.0)
        t_inf.append((t2 - t1) * 1000.0)
        t_post.append((t3 - t2) * 1000.0)
        t_total.append((t3 - t0) * 1000.0)

    stages = {
        "preprocess_ms": round(float(np.mean(t_pre)), 3),
        "inference_ms": round(float(np.mean(t_inf)), 3),
        "postprocess_ms": round(float(np.mean(t_post)), 3),
        "end_to_end_ms": round(float(np.mean(t_total)), 3),
        "e2e_p95_ms": round(float(np.percentile(t_total, 95)), 3),
        "e2e_fps": round(1000.0 / float(np.mean(t_total)), 2),
    }
    bottleneck = max(
        [("preprocess", stages["preprocess_ms"]), ("inference", stages["inference_ms"]), ("postprocess", stages["postprocess_ms"])],
        key=lambda item: item[1],
    )[0]
    return {
        "model": model_rel,
        "frames": len(frames),
        "stages": stages,
        "bottleneck": bottleneck,
        "sample_prediction": {"class_id": last_pred[0], "confidence": round(last_pred[1], 4)},
    }


def main() -> None:
    candidates = [
        "models/onnx_quant/mobilenet_v3_small_int8_dyn.onnx",
        "models/onnx/mobilenet_v3_small.onnx",
    ]
    profiles = []
    for rel in candidates:
        if (ROOT / rel).exists():
            profiles.append(profile_pipeline(rel))

    out_path = REPORTS_DIR / "lab05_pipeline_profile.json"
    out_path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    for p in profiles:
        print(p["model"], "-> bottleneck:", p["bottleneck"], p["stages"])
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
