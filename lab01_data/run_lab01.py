from pathlib import Path
import cv2
import matplotlib.pyplot as plt

from data_pipeline import (
    audit_dataset,
    aug_brightness_contrast,
    aug_horizontal_flip,
    aug_rotate_zoom,
    preprocess_image,
    save_manifest,
    set_seed,
    stratified_split,
)


def main() -> None:
    set_seed(42)
    raw_dir = Path("data/raw")
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Аудит датасету
    stats = audit_dataset(raw_dir)
    print("=== АУДИТ ДАТАСЕТУ ===")
    print(f"Класи ({len(stats['classes'])}): {stats['classes']}")
    print(f"Всього валідних зображень: {stats['total_valid']}")
    print(f"Пошкоджених/нечитабельних файлів: {stats['corrupted_count']}")
    print(f"Кількість по класах: {stats['per_class_counts']}")
    print(f"Топ-5 розмірів (W x H): {stats['top_sizes_wh']}")

    # 2. Перевірка preprocessing
    sample_path, sample_label = stats["samples"][0]
    img_bgr = cv2.imread(str(sample_path))
    processed = preprocess_image(img_bgr, img_size=(224, 224), normalize="0_1")
    print("\n=== ПЕРЕВІРКА PREPROCESSING ===")
    print(f"Файл: {sample_path.name} | Клас: {sample_label}")
    print(f"Вихідна форма (BGR): {img_bgr.shape}, dtype={img_bgr.dtype}")
    print(f"Після preprocessing (RGB): {processed.shape}, dtype={processed.dtype}, "
          f"min={processed.min():.3f}, max={processed.max():.3f}")

    # 3. Візуалізація аугментацій (До / Після)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (224, 224))
    aug1 = aug_horizontal_flip(img_rgb)
    aug2 = aug_rotate_zoom(img_rgb, angle=15.0, scale=1.08)
    aug3 = aug_brightness_contrast(img_rgb, alpha=1.25, beta=25.0)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    titles = ["Оригінал (RGB)", "Horizontal Flip", "Rotate +15° & Zoom", "Brightness/Contrast"]
    for ax, im, title in zip(axes, [img_rgb, aug1, aug2, aug3], titles):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(reports_dir / "lab01_augmentations.png", dpi=150)
    plt.close()

    # 4. Графік розподілу класів
    classes = list(stats["per_class_counts"].keys())
    counts = [stats["per_class_counts"][c] for c in classes]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(classes, counts, color="#4C72B0")
    plt.title("Розподіл зображень за класами")
    plt.xlabel("Клас")
    plt.ylabel("Кількість зображень")
    for bar, cnt in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(cnt), ha="center")
    plt.tight_layout()
    plt.savefig(reports_dir / "lab01_class_distribution.png", dpi=150)
    plt.close()

    # 5. Сітка по 4 приклади кожного класу
    by_class: dict[str, list[Path]] = {}
    for p, lbl in stats["samples"]:
        by_class.setdefault(lbl, []).append(p)

    n_examples = 4
    fig, axes = plt.subplots(len(classes), n_examples, figsize=(12, 3 * len(classes)))
    for r, cls in enumerate(classes):
        for c in range(n_examples):
            ax = axes[r, c]
            ax.axis("off")
            im = cv2.cvtColor(cv2.imread(str(by_class[cls][c])), cv2.COLOR_BGR2RGB)
            ax.imshow(cv2.resize(im, (224, 224)))
            if c == 0:
                ax.set_title(f"Клас: {cls}", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(reports_dir / "lab01_class_samples.png", dpi=150)
    plt.close()

    # 6. Стратифікований split (70% / 15% / 15%) та збереження маніфесту
    splits = stratified_split(stats["samples"], train_ratio=0.70, val_ratio=0.15, seed=42)
    save_manifest(splits, "data/splits_manifest.json")
    print("\n=== РОЗБИТТЯ ДАТАСЕТУ (seed=42) ===")
    for part in ("train", "val", "test"):
        print(f"{part}: {len(splits[part])} зображень")
    print("\nГотово! Графіки збережено у папку reports/, маніфест — у data/splits_manifest.json")


if __name__ == "__main__":
    main()