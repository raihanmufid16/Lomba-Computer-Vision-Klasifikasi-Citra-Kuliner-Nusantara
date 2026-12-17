"""Prediksi data uji dan tulis berkas submission."""

import pandas as pd
import timm
import torch
from PIL import Image
from tqdm import tqdm

from .config import Config
from .data import eval_transform, list_images


def predict(config):
    checkpoint = torch.load(config.checkpoint, map_location=config.device)
    class_names = checkpoint["class_names"]
    model = timm.create_model(
        config.model_name, pretrained=False, num_classes=len(class_names)
    ).to(config.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    transform = eval_transform(config.image_size)
    labels = []
    with torch.no_grad():
        for path in tqdm(list_images(config.test_dir)):
            image = transform(Image.open(path).convert("RGB")).unsqueeze(0)
            labels.append(class_names[model(image.to(config.device)).argmax(1).item()])

    # Label dipasangkan berdasarkan urutan: nama berkas uji harus seurut dengan kolom ID
    ids = pd.read_csv(config.test_ids)["ID"]
    if len(ids) != len(labels):
        raise ValueError(f"Jumlah ID ({len(ids)}) dan citra uji ({len(labels)}) berbeda")

    submission = pd.DataFrame({"ID": ids, "label": labels})
    config.submission.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(config.submission, index=False)
    return submission


if __name__ == "__main__":
    predict(Config())
