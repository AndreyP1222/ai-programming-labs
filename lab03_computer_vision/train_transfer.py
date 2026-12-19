from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAB02_DIR = PROJECT_ROOT / "lab02_cnn"

# Потрібно для внутрішнього імпорту `from dataset import ...` у lab02_cnn/train_eval.py
if str(LAB02_DIR) not in sys.path:
    sys.path.insert(0, str(LAB02_DIR))


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не вдалося завантажити модуль {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_dataset_mod = _load_module("dataset", LAB02_DIR / "dataset.py")
_train_eval_mod = _load_module("train_eval", LAB02_DIR / "train_eval.py")

build_dataloaders = _dataset_mod.build_dataloaders
plot_confusion_matrix = _train_eval_mod.plot_confusion_matrix
plot_training_curves = _train_eval_mod.plot_training_curves
run_epoch = _train_eval_mod.run_epoch
set_seed = _train_eval_mod.set_seed


def build_mobilenet_v3(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3: Transfer Learning with MobileNetV3-Small")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fine-tune", action="store_true", help="Розморозити backbone для fine-tuning")
    args = parser.parse_args()

    set_seed(args.seed)

    manifest_path = PROJECT_ROOT / "data" / "splits_manifest.json"
    raw_dir = PROJECT_ROOT / "data" / "raw"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_name = "fine_tuning" if args.fine_tune else "feature_extraction"
    print(f"Пристрій: {device} | Режим: {mode_name}")

    train_loader, val_loader, test_loader, classes = build_dataloaders(
        project_root=PROJECT_ROOT,
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        batch_size=args.batch_size,
        num_workers=0,
    )

    model = build_mobilenet_v3(num_classes=len(classes), freeze_backbone=not args.fine_tune).to(device)
    criterion = nn.CrossEntropyLoss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_ckpt = models_dir / "lab03_mobilenetv3_best.pt"
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    t_start = time.perf_counter()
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
                    "mode": mode_name,
                    "arch": "mobilenet_v3_small",
                },
                best_ckpt,
            )

    train_time_sec = time.perf_counter() - t_start
    plot_training_curves(history, reports_dir / "lab03_training_curves.png")

    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for inputs, targets, _ in test_loader:
            logits = model(inputs.to(device))
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report_txt = classification_report(y_true, y_pred, target_names=classes, zero_division=0)

    print("\n=== LAB 3 TEST EVALUATION (MobileNetV3-Small) ===")
    print(f"Train time: {train_time_sec:.1f}s | Best Val Acc (epoch {checkpoint['epoch']}): {best_val_acc:.4f}")
    print(
        f"Test Accuracy: {acc:.4f} | Macro Precision: {prec_macro:.4f} | "
        f"Macro Recall: {rec_macro:.4f} | Macro F1: {f1_macro:.4f}"
    )
    print(report_txt)

    plot_confusion_matrix(cm, classes, reports_dir / "lab03_confusion_matrix.png")

    summary = {
        "arch": "mobilenet_v3_small",
        "mode": mode_name,
        "train_time_sec": round(train_time_sec, 2),
        "best_epoch": checkpoint["epoch"],
        "best_val_acc": best_val_acc,
        "test_accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_txt,
    }
    (reports_dir / "lab03_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
