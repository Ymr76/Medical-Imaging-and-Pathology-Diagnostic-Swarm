"""
Swin Transformer Fine-Tuning for Chest CT Scan Classification.

Fine-tunes a pretrained Swin-Tiny model on the Chest CT-Scan dataset
with optimizations for RTX 3050 (4-8GB VRAM):
  - Mixed precision training (FP16)
  - Frozen early stages
  - Gradient accumulation
  - Conservative batch size

Classes: adenocarcinoma, large.cell.carcinoma, normal, squamous.cell.carcinoma
"""
import os
import sys
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.models import swin_t, Swin_T_Weights
from torch.amp import autocast, GradScaler
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from config import (
    DATA_DIR, MODELS_DIR, OUTPUT_DIR, MODEL_CHECKPOINT,
    CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE, BATCH_SIZE,
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    GRADIENT_ACCUMULATION_STEPS, NUM_WORKERS,
    FREEZE_STAGES, DEVICE,
)


def get_transforms():
    """Get training and evaluation transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, eval_transform


def find_split_dir(base_dir, split_name):
    """Find the actual directory for a split (handles case variations)."""
    for variant in [split_name, split_name.capitalize(), split_name.upper()]:
        candidate = base_dir / variant
        if candidate.exists():
            return candidate
    return None


def build_model():
    """Build Swin-Tiny model with frozen early stages and custom head."""
    print(f"\n🧠 Building Swin-Tiny model ({NUM_CLASSES} classes)...")

    # Load pretrained Swin-Tiny
    weights = Swin_T_Weights.IMAGENET1K_V1
    model = swin_t(weights=weights)

    # Freeze early stages to save VRAM
    if FREEZE_STAGES > 0:
        frozen_params = 0
        for name, param in model.named_parameters():
            # Swin features are in model.features[0..7]
            # Each "stage" consists of 2 sequential modules
            stage_idx = -1
            if "features" in name:
                parts = name.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    feature_idx = int(parts[1])
                    stage_idx = feature_idx // 2

            if stage_idx >= 0 and stage_idx < FREEZE_STAGES:
                param.requires_grad = False
                frozen_params += param.numel()

        total_params = sum(p.numel() for p in model.parameters())
        print(f"   ❄️  Frozen {frozen_params:,} / {total_params:,} parameters "
              f"(stages 0-{FREEZE_STAGES - 1})")

    # Replace classification head
    in_features = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, NUM_CLASSES),
    )
    print(f"   🎯 Head: Linear({in_features} → {NUM_CLASSES})")

    model = model.to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   📊 Trainable parameters: {trainable:,}")

    return model


def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch):
    """Train for one epoch with mixed precision and gradient accumulation."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]",
                leave=False, ncols=100)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        # Mixed precision forward pass
        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss = loss / GRADIENT_ACCUMULATION_STEPS

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()

        # Step optimizer every N batches
        if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Metrics
        running_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            "loss": f"{running_loss / (batch_idx + 1):.4f}",
            "acc": f"{100. * correct / total:.1f}%",
        })

    avg_loss = running_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion):
    """Evaluate model on validation/test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Evaluating", leave=False, ncols=100):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def plot_training_history(history, save_path):
    """Plot training curves and save to file."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(history["train_loss"], label="Train Loss", color="#FF6B35", linewidth=2)
    axes[0].plot(history["val_loss"], label="Val Loss", color="#004E89", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    axes[1].plot(history["train_acc"], label="Train Acc", color="#FF6B35", linewidth=2)
    axes[1].plot(history["val_acc"], label="Val Acc", color="#004E89", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 Training curves saved to {save_path}")


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel="True Label",
           xlabel="Predicted Label",
           title="Confusion Matrix")

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Confusion matrix saved to {save_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("  Swin Transformer Fine-Tuning — Chest CT Scan")
    print(f"  Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)

    # ---- Data Loading ----
    train_transform, eval_transform = get_transforms()

    train_dir = find_split_dir(DATA_DIR, "train")
    val_dir = find_split_dir(DATA_DIR, "valid") or find_split_dir(DATA_DIR, "val")
    test_dir = find_split_dir(DATA_DIR, "test")

    if train_dir is None:
        print("❌ Training directory not found! Run download_dataset.py first.")
        sys.exit(1)

    print(f"\n📂 Train: {train_dir}")
    print(f"📂 Valid: {val_dir}")
    print(f"📂 Test:  {test_dir}")

    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_transform) if val_dir else None
    test_dataset = datasets.ImageFolder(str(test_dir), transform=eval_transform) if test_dir else None

    print(f"\n📊 Dataset sizes:")
    print(f"   Train: {len(train_dataset)} images")
    if val_dataset:
        print(f"   Valid: {len(val_dataset)} images")
    if test_dataset:
        print(f"   Test:  {len(test_dataset)} images")
    print(f"   Classes: {train_dataset.classes}")

    # Update class-to-index mapping
    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    ) if val_dataset else None
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    ) if test_dataset else None

    # ---- Model ----
    model = build_model()

    # ---- Training Setup ----
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6,
    )
    scaler = GradScaler()

    # ---- Training Loop ----
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\n🚀 Starting training for {NUM_EPOCHS} epochs...")
    print(f"   Batch size: {BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} "
          f"(effective: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS})")
    print(f"   Learning rate: {LEARNING_RATE}")
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # Validate
        if val_loader:
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
        else:
            val_loss, val_acc = 0.0, 0.0

        scheduler.step()

        # Print epoch summary
        lr = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch + 1:2d}/{NUM_EPOCHS} │ "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% │ "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% │ "
              f"LR: {lr:.2e}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
            }, MODEL_CHECKPOINT)
            print(f"  💾 Best model saved! (Val Acc: {val_acc:.1f}%)")

    elapsed = time.time() - start_time
    print(f"\n⏱️  Training completed in {elapsed / 60:.1f} minutes")
    print(f"🏆 Best validation accuracy: {best_val_acc:.1f}%")

    # ---- Plot Training History ----
    plot_training_history(history, OUTPUT_DIR / "training_curves.png")

    # ---- Test Evaluation ----
    if test_loader and MODEL_CHECKPOINT.exists():
        print("\n" + "=" * 60)
        print("  Test Set Evaluation")
        print("=" * 60)

        # Load best model
        checkpoint = torch.load(MODEL_CHECKPOINT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion)
        print(f"\n📊 Test Accuracy: {test_acc:.1f}%")
        print(f"📊 Test Loss: {test_loss:.4f}")

        # Classification report
        target_names = [idx_to_class[i] for i in range(NUM_CLASSES)]
        report = classification_report(labels, preds, target_names=target_names)
        print(f"\n{report}")

        # Save classification report
        with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
            f.write(f"Test Accuracy: {test_acc:.1f}%\n")
            f.write(f"Test Loss: {test_loss:.4f}\n\n")
            f.write(report)

        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        plot_confusion_matrix(cm, target_names, OUTPUT_DIR / "confusion_matrix.png")

        # Save metrics as JSON
        metrics = {
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "best_val_accuracy": best_val_acc,
            "training_time_minutes": elapsed / 60,
            "epochs": NUM_EPOCHS,
            "history": history,
        }
        with open(OUTPUT_DIR / "training_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    # ---- Copy a sample scan for demo ----
    if test_dir:
        from config import PATIENT_DATA_DIR
        import shutil
        for class_dir in test_dir.iterdir():
            if class_dir.is_dir():
                images = list(class_dir.glob("*.*"))
                if images:
                    sample = images[0]
                    dest = PATIENT_DATA_DIR / f"sample_{class_dir.name}{sample.suffix}"
                    if not dest.exists():
                        shutil.copy2(str(sample), str(dest))
                        print(f"📋 Copied sample scan: {dest.name}")

    print("\n✅ Training pipeline complete!")
    print(f"   Model checkpoint: {MODEL_CHECKPOINT}")
    print(f"   Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
