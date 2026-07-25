"""
train.py
========
Local (Windows + CUDA) replacement for the Colab training cells (Cells 7-10).

Trains an EfficientNetB3 classifier head on the PlantVillage train/val split,
evaluates on the held-out test split, and saves:
  models/best_model.pt        - checkpoint (weights + class names + config)
  models/class_names.json     - class list
  models/training_curves.png  - loss/accuracy curves

Run directly:
    python src/train.py
    python src/train.py --epochs 10 --batch-size 16
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from prepare_data import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, prepare
from gradcam import generate_gradcam_grid

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_dataloaders(data_dir: Path, batch_size: int, num_workers: int):
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=val_tf)

    # num_workers=0 is the safe default on Windows (avoids multiprocessing
    # spawn issues under the `if __name__ == "__main__"` guard requirement).
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_ds.classes


def build_model(num_classes: int, dropout: float, device: torch.device):
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(512, num_classes),
    )
    return model.to(device)


def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type):
            out = model(imgs)
            loss = criterion(out, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast(device_type=device.type):
            out = model(imgs)
            loss = criterion(out, labels)
        loss_sum += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train the plant disease classifier locally.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32,
                         help="Reduce to 16 if you hit CUDA out-of-memory on an 8GB card.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=4,
                         help="Windows: keep this modest (2-4); 0 disables multiprocessing.")
    parser.add_argument("--skip-gradcam", action="store_true",
                         help="Skip Grad-CAM grid generation after training.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: no CUDA GPU detected — training will be slow on CPU.")

    prepare()  # no-op if data/train already exists

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        DATA_DIR, args.batch_size, args.num_workers)
    num_classes = len(class_names)

    print(f"Classes : {num_classes}")
    print(f"Train   : {len(train_loader.dataset):,}")
    print(f"Val     : {len(val_loader.dataset):,}")
    print(f"Test    : {len(test_loader.dataset):,}")

    model = build_model(num_classes, args.dropout, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total_p:,} ({trainable / total_p * 100:.1f}%)")

    # Class weights to handle imbalance.
    counts = torch.zeros(num_classes)
    for _, labels in train_loader:
        for l in labels:
            counts[l] += 1
    weights = (1.0 / (counts + 1e-6))
    weights = (weights / weights.sum() * num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    model_save_path = MODELS_DIR / "best_model.pt"
    best_val_acc = 0.0
    history = []

    print(f"\nStarting training ({args.epochs} epochs)...\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history.append({"epoch": epoch, "tr_loss": tr_loss, "tr_acc": tr_acc,
                         "vl_loss": vl_loss, "vl_acc": vl_acc})

        saved = ""
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": vl_acc,
                "class_names": class_names,
                "config": {
                    "img_size": IMG_SIZE,
                    "dropout": args.dropout,
                    "batch_size": args.batch_size,
                },
            }, model_save_path)
            saved = "  [saved]"

        print(f"Ep {epoch:02d}/{args.epochs}  "
              f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.4f}  "
              f"vl_loss={vl_loss:.4f}  vl_acc={vl_acc:.4f}  "
              f"({elapsed:.0f}s){saved}")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")

    # Training curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    hist_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(hist_df["epoch"], hist_df["tr_loss"], label="Train")
    axes[0].plot(hist_df["epoch"], hist_df["vl_loss"], label="Val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["tr_acc"], label="Train")
    axes[1].plot(hist_df["epoch"], hist_df["vl_acc"], label="Val")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend()

    plt.tight_layout()
    curves_path = MODELS_DIR / "training_curves.png"
    plt.savefig(curves_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {curves_path}")

    # Test evaluation using the best checkpoint.
    ckpt = torch.load(model_save_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            preds = model(imgs.to(device)).argmax(1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    test_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)\n")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # Save class names alongside the model.
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Grad-CAM grid on random test samples -> outputs/
    if not args.skip_gradcam:
        generate_gradcam_grid(model, device, DATA_DIR, class_names, OUTPUTS_DIR)

    print("\n=== Summary ===")
    print(f"Best val acc : {best_val_acc:.4f}")
    print(f"Test acc     : {test_acc:.4f}")
    print(f"Model saved  : {model_save_path}")
    print(f"Class names  : {MODELS_DIR / 'class_names.json'}")
    print(f"Curves       : {curves_path}")
    if not args.skip_gradcam:
        print(f"Grad-CAM     : {OUTPUTS_DIR / 'gradcam_samples.png'}")


if __name__ == "__main__":
    main()
