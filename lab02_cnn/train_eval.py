from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders
from model import WeatherCNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for inputs, targets, _ in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += inputs.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def plot_training_curves(history: Dict[str, List[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="train loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="val loss")
    ax1.set_title("Loss за епохами")
    ax1.set_xlabel("Епоха")
    ax1.set_ylabel("CrossEntropyLoss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], marker="o", label="train acc")
    ax2.plot(epochs, history["val_acc"], marker="s", label="val acc")
    ax2.set_title("Accuracy за епохами")
    ax2.set_xlabel("Епоха")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    ax.set_title("Confusion Matrix (Test Set)")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor.cpu() * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def plot_predictions_grid(
    samples: List[Tuple[torch.Tensor, int, int, float, str]],
    classes: List[str],
    title: str,
    out_path: Path,
    count: int = 5,
) -> None:
    chosen = samples[:count]
    if not chosen:
        return

    fig, axes = plt.subplots(1, len(chosen), figsize=(3.4 * len(chosen), 3.8))
    if len(chosen) == 1:
        axes = [axes]

    for ax, (tensor, true_idx, pred_idx, conf, _) in zip(axes, chosen):
        ax.imshow(denormalize_image(tensor))
        ok = true_idx == pred_idx
        ax.set_title(
            f"T: {classes[true_idx]}\nP: {classes[pred_idx]} ({conf:.2f})",
            color="darkgreen" if ok else "crimson",
            fontsize=9.5,
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2: Train and evaluate WeatherCNN")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / "data" / "splits_manifest.json"
    raw_dir = project_root / "data" / "raw"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Пристрій: {device}")

    train_loader, val_loader, test_loader, classes = build_dataloaders(
        project_root=project_root,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        batch_size=args.batch_size,
        num_workers=0,
    )

    model = WeatherCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_ckpt = models_dir / "lab02_best_cnn.pt"
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} acc={va_acc:.4f}"
        )

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                },
                best_ckpt,
            )

    plot_training_curves(history, reports_dir / "lab02_training_curves.png")

    # Оцінювання найкращої моделі на test-наборі
    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    correct_samples = []
    wrong_samples = []

    with torch.no_grad():
        for inputs, targets, paths in test_loader:
            inputs_dev = inputs.to(device)
            probs = torch.softmax(model(inputs_dev), dim=1).cpu()
            confs, preds = probs.max(dim=1)

            for i in range(inputs.size(0)):
                t_idx = int(targets[i].item())
                p_idx = int(preds[i].item())
                conf = float(confs[i].item())
                y_true.append(t_idx)
                y_pred.append(p_idx)
                entry = (inputs[i], t_idx, p_idx, conf, paths[i])
                if t_idx == p_idx:
                    correct_samples.append(entry)
                else:
                    wrong_samples.append(entry)

    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report_txt = classification_report(y_true, y_pred, target_names=classes, zero_division=0)

    print("\n=== TEST EVALUATION ===")
    print(f"Best Val Acc (epoch {checkpoint['epoch']}): {best_val_acc:.4f}")
    print(f"Test Accuracy: {acc:.4f} | Macro Precision: {prec_macro:.4f} | Macro Recall: {rec_macro:.4f} | Macro F1: {f1_macro:.4f}")
    print(report_txt)

    plot_confusion_matrix(cm, classes, reports_dir / "lab02_confusion_matrix.png")
    plot_predictions_grid(
        sorted(correct_samples, key=lambda x: -x[3]),
        classes,
        "Правильні прогнози (Test Set)",
        reports_dir / "lab02_correct_predictions.png",
        count=5,
    )
    plot_predictions_grid(
        sorted(wrong_samples, key=lambda x: -x[3]),
        classes,
        "Помилкові прогнози (Test Set)",
        reports_dir / "lab02_wrong_predictions.png",
        count=5,
    )

    summary = {
        "best_epoch": checkpoint["epoch"],
        "best_val_acc": best_val_acc,
        "test_accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_txt,
        "correct_count": len(correct_samples),
        "wrong_count": len(wrong_samples),
        "wrong_examples": [
            {
                "path": p,
                "true": classes[t],
                "pred": classes[pr],
                "confidence": round(c, 4),
            }
            for _, t, pr, c, p in wrong_samples[:10]
        ],
    }
    (reports_dir / "lab02_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
