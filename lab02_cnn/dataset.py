from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


class WeatherManifestDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, str]],
        root_dir: Path,
        class_to_idx: Dict[str, int],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.records = records
        self.root_dir = root_dir
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        rel_path = Path(rec["path"])
        candidates = [
            rel_path,
            self.root_dir / rel_path,
            self.root_dir.parent / rel_path,
            self.root_dir.parent.parent / rel_path,
        ]
        img_path = next((p for p in candidates if p.exists()), candidates[1])

        label_name = rec["label"]
        target = self.class_to_idx[label_name]

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

        tensor = self.transform(rgb_img) if self.transform else transforms.ToTensor()(rgb_img)
        return tensor, target, str(img_path)


def _extract_split_records(manifest: dict, split_name: str, raw_dir: Path) -> List[Dict[str, str]]:
    splits_section = manifest.get("splits", manifest)
    raw_items = splits_section.get(split_name, [])
    records: List[Dict[str, str]] = []

    classes = manifest.get("classes")
    if not classes:
        classes = sorted({p.name for p in raw_dir.iterdir() if p.is_dir()})

    for item in raw_items:
        if isinstance(item, dict):
            path = item.get("path") or item.get("filepath") or item.get("file")
            label = item.get("label") or item.get("class")
            if label is None and "label_idx" in item:
                label = classes[int(item["label_idx"])]
            if path and label:
                records.append({"path": path, "label": label})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            path, label = item[0], item[1]
            if isinstance(label, int):
                label = classes[label]
            records.append({"path": str(path), "label": str(label)})

    return records


def build_dataloaders(
    project_root: Path,
    manifest_path: Path,
    raw_dir: Path,
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    classes = sorted(
        manifest.get("classes")
        or [p.name for p in raw_dir.iterdir() if p.is_dir()]
    )
    class_to_idx = {name: i for i, name in enumerate(classes)}

    train_records = _extract_split_records(manifest, "train", raw_dir)
    val_records = _extract_split_records(manifest, "val", raw_dir)
    test_records = _extract_split_records(manifest, "test", raw_dir)

    if not (train_records and val_records and test_records):
        raise ValueError(
            "Не вдалося зчитати train/val/test записи з data/splits_manifest.json. "
            "Перевір структуру ключів маніфесту або адаптуй _extract_split_records()."
        )

    train_tf, eval_tf = get_transforms(img_size=img_size)

    train_ds = WeatherManifestDataset(train_records, raw_dir, class_to_idx, transform=train_tf)
    val_ds = WeatherManifestDataset(val_records, raw_dir, class_to_idx, transform=eval_tf)
    test_ds = WeatherManifestDataset(test_records, raw_dir, class_to_idx, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, classes
