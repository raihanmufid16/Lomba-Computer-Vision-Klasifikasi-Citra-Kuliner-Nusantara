"""Latih EfficientNet-B3 dan simpan bobot dengan akurasi validasi terbaik."""

import random

import timm
import torch
from torch import nn

from .config import Config
from .data import build_loaders
from .engine import run_epoch


def train(config):
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    train_loader, val_loader, class_names = build_loaders(config)

    model = timm.create_model(
        config.model_name, pretrained=config.pretrained, num_classes=len(class_names)
    ).to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=2)

    config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, config.device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, config.device)
        scheduler.step(val_loss)
        print(
            f"Epoch {epoch}/{config.epochs} | train {train_loss:.4f} / {train_acc:.4f}"
            f" | val {val_loss:.4f} / {val_acc:.4f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(
                {"model": model.state_dict(), "class_names": class_names, "acc": val_acc},
                config.checkpoint,
            )
    return best_accuracy


if __name__ == "__main__":
    train(Config())
