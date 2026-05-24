# training/train_segmentation.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: Train the U-Net on our preprocessed MRI slices.
#
# TRAINING LOOP (what happens every epoch):
#   1. Load a batch of MRI slices + their ground truth masks
#   2. Pass through U-Net → get predicted mask
#   3. Compare prediction vs ground truth → compute loss
#   4. Backpropagation → update model weights
#   5. Repeat until loss stops improving
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(__file__))
from unet import UNet


# ─── DATASET CLASS ────────────────────────────────────────────────────────────
# PyTorch needs a Dataset class that knows how to load one sample at a time.
class StrokeSliceDataset(Dataset):
    def __init__(self, processed_dir: str):
        self.dir       = Path(processed_dir)
        # Find all image files (not mask files)
        self.img_files = sorted(self.dir.glob('*_img.npy'))
        print(f"  Dataset loaded: {len(self.img_files)} slices found")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path  = self.img_files[idx]
        mask_path = Path(str(img_path).replace('_img.npy', '_mask.npy'))

        img  = np.load(str(img_path))    # (3, 128, 128)
        mask = np.load(str(mask_path))   # (128, 128)

        # Binarize mask: anything > 0.5 is lesion
        mask = (mask > 0.5).astype(np.float32)

        # Add channel dimension to mask: (128,128) → (1,128,128)
        mask = mask[np.newaxis, :, :]

        return torch.from_numpy(img), torch.from_numpy(mask)


# ─── LOSS FUNCTION: Dice Loss ─────────────────────────────────────────────────
# WHY NOT regular cross-entropy?
# Stroke lesions are TINY compared to the whole brain.
# If the model predicts "no lesion everywhere" it gets 95% accuracy
# but is completely useless. Dice loss specifically rewards finding
# the small lesion region correctly.
#
# Dice = 2 * (overlap) / (total predicted + total actual)
# Perfect prediction = Dice of 1.0, so Dice Loss = 0.0
def dice_loss(pred: torch.Tensor,
              target: torch.Tensor,
              smooth: float = 1.0) -> torch.Tensor:
    pred   = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (
        pred.sum() + target.sum() + smooth
    )


# ─── COMBINED LOSS ────────────────────────────────────────────────────────────
# Using both Dice + BCE gives better results than either alone:
# - Dice handles class imbalance (tiny lesion vs large background)
# - BCE provides stable gradients for pixel-level accuracy
def combined_loss(pred: torch.Tensor,
                  target: torch.Tensor) -> torch.Tensor:
    return (0.5 * dice_loss(pred, target) +
            0.5 * nn.BCELoss()(pred, target))


# ─── DICE SCORE (metric, not loss) ────────────────────────────────────────────
# Same formula but used to MEASURE performance (higher = better)
def dice_score(pred: torch.Tensor,
               target: torch.Tensor,
               threshold: float = 0.5) -> float:
    pred_binary = (pred > threshold).float()
    pred_f      = pred_binary.view(-1)
    target_f    = target.view(-1)
    intersection = (pred_f * target_f).sum()
    return float((2 * intersection + 1) /
                 (pred_f.sum() + target_f.sum() + 1))


# ─── TRAINING FUNCTION ────────────────────────────────────────────────────────
def train(
    data_dir:   str = 'dataset/processed',
    save_dir:   str = 'models/segmentation',
    epochs:     int = 30,
    batch_size: int = 4,
    lr:         float = 1e-4,
):
    # ── Device setup for Apple Silicon ──
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using NVIDIA GPU (CUDA)")
    else:
        device = torch.device('cpu')
        print("Using CPU (training will be slower)")

    # ── Dataset ──
    print("\nLoading dataset...")
    dataset    = StrokeSliceDataset(data_dir)

    if len(dataset) == 0:
        print("ERROR: No slices found! Run preprocess.py first.")
        return

    train_size = int(0.85 * len(dataset))
    val_size   = len(dataset) - train_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                               shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                               shuffle=False, num_workers=0)

    print(f"  Train slices: {len(train_ds)}")
    print(f"  Val slices:   {len(val_ds)}")

    # ── Model ──
    model     = UNet(in_channels=3, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')

    print(f"\nStarting training for {epochs} epochs...\n")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | {'Val Dice':>10}")
    print("-" * 46)

    for epoch in range(1, epochs + 1):

        # ── TRAIN ──
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = combined_loss(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── VALIDATE ──
        model.eval()
        val_loss  = 0.0
        val_dice  = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds     = model(imgs)
                val_loss += combined_loss(preds, masks).item()
                val_dice += dice_score(preds, masks)
        val_loss /= len(val_loader)
        val_dice /= len(val_loader)

        scheduler.step(val_loss)

        # ── LOG ──
        print(f"{epoch:>6} | {train_loss:>10.4f} | {val_loss:>10.4f} | {val_dice:>10.4f}")

        # ── SAVE BEST MODEL ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),
                       f'{save_dir}/best_unet.pth')
            print(f"         ✓ Model saved (best val loss: {best_val_loss:.4f})")

    print(f"\nTraining complete!")
    print(f"Best model saved to: {save_dir}/best_unet.pth")


if __name__ == '__main__':
    train()