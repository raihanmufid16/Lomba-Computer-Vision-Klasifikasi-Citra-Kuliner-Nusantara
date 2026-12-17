"""Pindahkan citra yang hampir seluruhnya putih keluar dari folder latih."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config
from .data import list_images


def remove_blank(train_dir, target_dir=Path("data/blank"), threshold=240):
    moved = 0
    for path in list_images(train_dir):
        with Image.open(path) as image:
            brightness = np.asarray(image.convert("L")).mean()
        if brightness > threshold:
            destination = target_dir / path.relative_to(train_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, destination)
            moved += 1
    return moved


if __name__ == "__main__":
    print(f"{remove_blank(Config().train_dir)} citra dipindahkan")
