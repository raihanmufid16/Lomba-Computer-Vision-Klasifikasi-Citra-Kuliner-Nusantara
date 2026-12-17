"""Transformasi citra dan pemuatan dataset."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.15)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_loaders(config):
    """Bagi data latih menjadi train dan validasi, masing-masing dengan transformasinya."""
    build_train = train_transform if config.augment else eval_transform
    train_data = datasets.ImageFolder(config.train_dir, build_train(config.image_size))
    val_data = datasets.ImageFolder(config.train_dir, eval_transform(config.image_size))

    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(len(train_data), generator=generator).tolist()
    train_size = len(indices) - int(len(indices) * config.val_ratio)

    options = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    train_loader = DataLoader(Subset(train_data, indices[:train_size]), shuffle=True, **options)
    val_loader = DataLoader(Subset(val_data, indices[train_size:]), shuffle=False, **options)
    return train_loader, val_loader, train_data.classes


def list_images(directory):
    return sorted(
        path for path in Path(directory).rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
    )
