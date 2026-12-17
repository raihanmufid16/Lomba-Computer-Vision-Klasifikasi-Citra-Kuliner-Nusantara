"""Satu epoch pelatihan atau evaluasi."""

import torch
from tqdm import tqdm


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Kembalikan (loss, akurasi). Bobot diperbarui hanya jika optimizer diberikan."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total
