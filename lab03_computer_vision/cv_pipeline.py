from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_weather_cnn_class():
    model_file = PROJECT_ROOT / "lab02_cnn" / "model.py"
    spec = importlib.util.spec_from_file_location("lab02_model", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не вдалося знайти {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WeatherCNN


WeatherCNN = _load_weather_cnn_class()

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_frame_bgr(frame_bgr: np.ndarray, img_size: int = 224) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def postprocess_logits(logits: torch.Tensor, classes: List[str]) -> Tuple[str, float]:
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = torch.max(probs, dim=0)
    return classes[int(idx.item())], float(conf.item())


def draw_prediction(
    frame_bgr: np.ndarray, label: str, conf: float, fps: float | None = None
) -> np.ndarray:
    out = frame_bgr.copy()
    text = f"{label}: {conf * 100:.1f}%"
    if fps is not None:
        text += f" | {fps:.1f} FPS"
    cv2.rectangle(out, (8, 8), (360, 46), (20, 20, 20), -1)
    cv2.putText(
        out,
        text,
        (16, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (80, 255, 120),
        2,
        cv2.LINE_AA,
    )
    return out


def load_model(
    arch: str, ckpt_path: Path, device: torch.device
) -> Tuple[torch.nn.Module, List[str]]:
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]

    if arch == "weather_cnn":
        model = WeatherCNN(num_classes=len(classes)).to(device)
    elif arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, len(classes))
        model = model.to(device)
    else:
        raise ValueError(f"Невідома архітектура: {arch}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes


def load_test_image_paths(manifest_path: Path, raw_dir: Path) -> List[Path]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = data.get("splits", data)
    items = splits.get("test", [])
    paths: List[Path] = []
    for item in items:
        raw_p = item["path"] if isinstance(item, dict) else item[0]
        p = Path(raw_p)
        candidates = [p, raw_dir / p, PROJECT_ROOT / p]
        found = next((c for c in candidates if c.exists()), None)
        if found is not None:
            paths.append(found)
    return paths


def benchmark_model(
    arch: str,
    ckpt_path: Path,
    image_paths: List[Path],
    device: torch.device,
    warmup_runs: int = 10,
    max_frames: int = 172,
    save_preview_path: Path | None = None,
) -> dict:
    model, classes = load_model(arch, ckpt_path, device)
    paths = image_paths[:max_frames]

    # Warm-up (не враховується у статистику)
    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)

    pre_ms_list, infer_ms_list, post_ms_list, total_ms_list = [], [], [], []
    preview_tiles = []

    with torch.no_grad():
        for i, p in enumerate(paths):
            frame = cv2.imread(str(p))
            if frame is None:
                continue

            t0 = time.perf_counter()
            x = preprocess_frame_bgr(frame).to(device)
            t1 = time.perf_counter()
            logits = model(x)
            t2 = time.perf_counter()
            label, conf = postprocess_logits(logits.cpu(), classes)
            t3 = time.perf_counter()

            pre_ms = (t1 - t0) * 1000.0
            inf_ms = (t2 - t1) * 1000.0
            post_ms = (t3 - t2) * 1000.0
            tot_ms = (t3 - t0) * 1000.0

            pre_ms_list.append(pre_ms)
            infer_ms_list.append(inf_ms)
            post_ms_list.append(post_ms)
            total_ms_list.append(tot_ms)

            if save_preview_path is not None and i < 4:
                tile = cv2.resize(frame, (380, 260))
                tile = draw_prediction(
                    tile, label, conf, fps=1000.0 / max(tot_ms, 1e-6)
                )
                preview_tiles.append(tile)

    if save_preview_path is not None and len(preview_tiles) == 4:
        top = np.hstack(preview_tiles[:2])
        bottom = np.hstack(preview_tiles[2:4])
        grid = np.vstack([top, bottom])
        cv2.imwrite(str(save_preview_path), grid)

    avg_pre = float(np.mean(pre_ms_list))
    avg_inf = float(np.mean(infer_ms_list))
    avg_post = float(np.mean(post_ms_list))
    avg_total = float(np.mean(total_ms_list))
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    return {
        "arch": arch,
        "frames_tested": len(total_ms_list),
        "model_size_mb": round(size_mb, 2),
        "avg_preprocess_ms": round(avg_pre, 3),
        "avg_inference_ms": round(avg_inf, 3),
        "avg_postprocess_ms": round(avg_post, 3),
        "avg_total_ms": round(avg_total, 3),
        "inference_fps": round(1000.0 / max(avg_inf, 1e-6), 2),
        "end_to_end_fps": round(1000.0 / max(avg_total, 1e-6), 2),
    }


def run_video_stream(
    source: str, arch: str, ckpt_path: Path, device: torch.device
) -> None:
    model, classes = load_model(arch, ckpt_path, device)
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Не вдалося відкрити відеоджерело: {source}")

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            x = preprocess_frame_bgr(frame).to(device)
            logits = model(x)
            label, conf = postprocess_logits(logits.cpu(), classes)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 1e-6)

            vis = draw_prediction(frame, label, conf, fps=fps)
            cv2.imshow("Lab 3 — Weather CV Pipeline (ESC to exit)", vis)
            if cv2.waitKey(1) == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3: OpenCV Pipeline & Benchmark")
    parser.add_argument(
        "--mode", choices=["benchmark", "stream"], default="benchmark"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Шлях до відео або 0 для камери (для --mode stream)",
    )
    parser.add_argument(
        "--arch",
        choices=["weather_cnn", "mobilenet_v3_small"],
        default="mobilenet_v3_small",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "stream":
        ckpt = models_dir / (
            "lab02_best_cnn.pt"
            if args.arch == "weather_cnn"
            else "lab03_mobilenetv3_best.pt"
        )
        run_video_stream(args.source, args.arch, ckpt, device)
        return

    manifest_path = PROJECT_ROOT / "data" / "splits_manifest.json"
    raw_dir = PROJECT_ROOT / "data" / "raw"
    test_paths = load_test_image_paths(manifest_path, raw_dir)
    if len(test_paths) < 100:
        raise ValueError(
            f"Очікується щонайменше 100 зображень для benchmark, знайдено {len(test_paths)}."
        )

    results = []
    cnn_ckpt = models_dir / "lab02_best_cnn.pt"
    if cnn_ckpt.exists():
        results.append(
            benchmark_model("weather_cnn", cnn_ckpt, test_paths, device, warmup_runs=10)
        )

    mnet_ckpt = models_dir / "lab03_mobilenetv3_best.pt"
    if mnet_ckpt.exists():
        results.append(
            benchmark_model(
                "mobilenet_v3_small",
                mnet_ckpt,
                test_paths,
                device,
                warmup_runs=10,
                save_preview_path=reports_dir / "lab03_cv_preview.png",
            )
        )

    print("\n=== LAB 3 BENCHMARK (Warm-up: 10 runs, CPU) ===")
    for r in results:
        print(
            f"{r['arch']:18s} | size={r['model_size_mb']:5.2f} MB | "
            f"pre={r['avg_preprocess_ms']:5.2f} ms | infer={r['avg_inference_ms']:5.2f} ms | "
            f"post={r['avg_postprocess_ms']:5.2f} ms | total={r['avg_total_ms']:5.2f} ms | "
            f"e2e FPS={r['end_to_end_fps']:6.2f} | frames={r['frames_tested']}"
        )

    (reports_dir / "lab03_benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
