"""Konfigurasi eksperimen."""

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Config:
    train_dir: Path = Path("data/train")
    test_dir: Path = Path("data/test")
    test_ids: Path = Path("data/test.csv")
    checkpoint: Path = Path("models/best_efficientnet_b3.pth")
    submission: Path = Path("results/submission.csv")
    model_name: str = "tf_efficientnet_b3"
    image_size: int = 300
    batch_size: int = 12
    epochs: int = 10
    learning_rate: float = 1e-4
    val_ratio: float = 0.2
    seed: int = 42
    num_workers: int = 0
    pretrained: bool = True
    # False sesuai dengan run yang menghasilkan akurasi 87,65%
    augment: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
