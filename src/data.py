"""Dataset loading, the train/validation re-split, and image transforms."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def list_split(root: Path, split: str):
    """Return (paths, labels) for one of the official dataset splits."""
    paths, labels = [], []
    for label, cls in enumerate(CLASSES):
        for p in sorted((root / split / cls).glob("*.png")):
            paths.append(str(p))
            labels.append(label)
    return paths, labels


def make_splits(root: str, val_fraction: float = 0.1, seed: int = 0, cache: str | None = None):
    """Build train/val/test lists.

    The official validation split has only 16 images (8 per class), which is far too small
    for model selection, so it is merged into the training pool and a stratified
    `val_fraction` of that pool is held out instead. The official test split is untouched.
    """
    root = Path(root)
    if cache and Path(cache).exists():
        return json.loads(Path(cache).read_text())

    train_p, train_y = list_split(root, "train")
    val_p, val_y = list_split(root, "val")
    test_p, test_y = list_split(root, "test")

    pool_p, pool_y = train_p + val_p, train_y + val_y
    tr_p, va_p, tr_y, va_y = train_test_split(
        pool_p, pool_y, test_size=val_fraction, stratify=pool_y, random_state=seed
    )
    splits = {
        "train": {"paths": tr_p, "labels": tr_y},
        "val": {"paths": va_p, "labels": va_y},
        "test": {"paths": test_p, "labels": test_y},
    }
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(splits))
    return splits


def build_transforms(img_size: int = 224, train: bool = True):
    # X-rays are grayscale; replicate to 3 channels so ImageNet weights can be reused.
    if train:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class XrayDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i])
        return self.transform(img), self.labels[i]


def class_weights(labels) -> torch.Tensor:
    """Inverse-frequency weights so both classes contribute equally to the loss."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    return torch.tensor(len(labels) / (len(CLASSES) * counts), dtype=torch.float32)


def make_loaders(splits, img_size=224, batch_size=32, num_workers=4):
    loaders = {}
    for name, split in splits.items():
        ds = XrayDataset(split["paths"], split["labels"], build_transforms(img_size, train=name == "train"))
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
    return loaders
