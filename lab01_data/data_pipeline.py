from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def audit_dataset(raw_dir: str | Path) -> dict:
    """Перевіряє датасет: класи, кількість, роздільності та биті файли."""
    raw_path = Path(raw_dir)
    class_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir()])
    if len(class_dirs) < 3:
        raise ValueError(f"Потрібно мінімум 3 класи, знайдено: {len(class_dirs)}")

    valid_samples: list[tuple[Path, str]] = []
    corrupted_files: list[str] = []
    sizes: list[tuple[int, int]] = []
    per_class_counts: Counter[str] = Counter()

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for c_dir in class_dirs:
        class_name = c_dir.name
        for file_path in sorted(c_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                corrupted_files.append(str(file_path))
                continue
            h, w, _ = img.shape
            sizes.append((w, h))
            per_class_counts[class_name] += 1
            valid_samples.append((file_path, class_name))

    return {
        "classes": [d.name for d in class_dirs],
        "total_valid": len(valid_samples),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "per_class_counts": dict(per_class_counts),
        "top_sizes_wh": Counter(sizes).most_common(5),
        "samples": valid_samples,
    }


def preprocess_image(
    img_bgr: np.ndarray,
    img_size: tuple[int, int] = (224, 224),
    normalize: str = "0_1",
) -> np.ndarray:
    """BGR -> RGB -> resize -> нормалізація float32."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0

    if normalize == "0_1":
        return arr
    if normalize == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (arr - mean) / std
    raise ValueError(f"Невідомий тип нормалізації: {normalize}")


# --- 3 змістовно допустимі аугментації ---
def aug_horizontal_flip(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.flip(img_rgb, 1)


def aug_rotate_zoom(img_rgb: np.ndarray, angle: float = 12.0, scale: float = 1.08) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    return cv2.warpAffine(img_rgb, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def aug_brightness_contrast(img_rgb: np.ndarray, alpha: float = 1.2, beta: float = 20.0) -> np.ndarray:
    out = img_rgb.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def stratified_split(
    samples: list[tuple[Path, str]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Стратифіковане розбиття на train / val / test з фіксованим seed."""
    rng = random.Random(seed)
    by_class: dict[str, list[Path]] = {}
    for path, label in samples:
        by_class.setdefault(label, []).append(path)

    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for label, paths in sorted(by_class.items()):
        shuffled = list(paths)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        for p in shuffled[:n_train]:
            splits["train"].append({"path": p.as_posix(), "label": label})
        for p in shuffled[n_train : n_train + n_val]:
            splits["val"].append({"path": p.as_posix(), "label": label})
        for p in shuffled[n_train + n_val :]:
            splits["test"].append({"path": p.as_posix(), "label": label})

    return splits


def save_manifest(splits: dict, out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)


def load_split_arrays(
    manifest_path: str | Path,
    split_name: str,
    class_to_idx: dict[str, int],
    img_size: tuple[int, int] = (224, 224),
    normalize: str = "0_1",
) -> tuple[np.ndarray, np.ndarray]:
    """Готовий завантажувач для використання у ЛР №2."""
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        data = json.load(f)[split_name]

    x_list, y_list = [], []
    for item in data:
        img_bgr = cv2.imread(item["path"], cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        x_list.append(preprocess_image(img_bgr, img_size=img_size, normalize=normalize))
        y_list.append(class_to_idx[item["label"]])

    return np.stack(x_list), np.array(y_list, dtype=np.int64)