#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-supervised training script for DeepSeamNet on disjoint natural images.

Zero manual labels needed: crops random 3x3 grids from data/picture_cube_train/,
simulates physical bezel gaps (0..8 px/side) and per-face photometric shifts,
and trains a binary seam-continuation classifier distinguishing:
  - Positives (50%): true adjacent tile pairs across the seam
  - Hard negatives (35%): same-image wrong-neighbor or wrong-rotation pairs
  - Cross-image negatives (15%): pairs from two different images
"""

from __future__ import annotations

import glob
import os
import random
import sys
import time
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from deep_seam_net import DeepSeamNet

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _photometric_jitter(tile: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle independent brightness/contrast/color shift simulating 3D cube lighting."""
    arr = tile.astype(np.float32)
    alpha = rng.uniform(0.84, 1.16)
    beta = rng.uniform(-16.0, 16.0)
    tint = np.array([rng.uniform(0.93, 1.07) for _ in range(3)], dtype=np.float32)
    arr = arr * alpha * tint + beta
    return np.clip(arr, 0, 255).astype(np.uint8)


def _slice_3x3(img: np.ndarray, bezel_px: int, patch_h: int = 64) -> List[np.ndarray]:
    """Slice a 288x288 image into 9 patches with optional bezel gap cropping."""
    ts = 96
    tiles: List[np.ndarray] = []
    for r in range(3):
        for c in range(3):
            t = img[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts]
            if bezel_px > 0:
                t = t[bezel_px:ts - bezel_px, bezel_px:ts - bezel_px]
            t = cv2.resize(t, (patch_h, patch_h), interpolation=cv2.INTER_AREA)
            tiles.append(t)
    return tiles


# All 12 directed horizontal+vertical adjacent pairs in a 3x3 grid normalized to Left->Right:
# (idx_a, idx_b, rot_cw_both)
_ADJ_PAIRS = [
    # Horizontal (already Left->Right, rot=0)
    (0, 1, 0), (1, 2, 0),
    (3, 4, 0), (4, 5, 0),
    (6, 7, 0), (7, 8, 0),
    # Reverse horizontal (rot=2 flips Right->Left into Left->Right)
    (1, 0, 2), (2, 1, 2),
    (4, 3, 2), (5, 4, 2),
    (7, 6, 2), (8, 7, 2),
    # Vertical: bottom tile's Top touches top tile's Bottom -> rot=1 (90 CW) puts bottom on Left, top on Right
    (3, 0, 1), (6, 3, 1),
    (4, 1, 1), (7, 4, 1),
    (5, 2, 1), (8, 5, 1),
    # Vertical opposite: top tile's Bottom touches bottom tile's Top -> rot=3 (90 CCW) puts top on Left
    (0, 3, 3), (3, 6, 3),
    (1, 4, 3), (4, 7, 3),
    (2, 5, 3), (5, 8, 3),
]


class SeamPairDataset(Dataset):
    def __init__(
        self,
        images: List[np.ndarray],
        length: int,
        patch_h: int = 64,
        strip_w: int = 32,
        is_train: bool = True,
        seed: int = 42,
    ):
        self.images = images
        self.length = length
        self.patch_h = patch_h
        self.strip_w = strip_w
        self.is_train = is_train
        self.base_seed = seed

    def __len__(self) -> int:
        return self.length

    def _random_288(self, img: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = img.shape[:2]
        if self.is_train:
            crop_s = rng.randint(int(min(h, w) * 0.65), min(h, w))
            y0 = rng.randint(0, h - crop_s)
            x0 = rng.randint(0, w - crop_s)
            sub = img[y0:y0 + crop_s, x0:x0 + crop_s]
            sub = cv2.resize(sub, (288, 288), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5:
                sub = np.ascontiguousarray(sub[:, ::-1, :])
            rot = rng.randint(0, 3)
            if rot:
                sub = np.ascontiguousarray(np.rot90(sub, k=-rot))
            return sub
        return cv2.resize(img, (288, 288), interpolation=cv2.INTER_AREA)

    def __getitem__(self, idx: int):
        rng = random.Random(self.base_seed + idx * 7919 + (random.randint(0, 10**9) if self.is_train else 0))
        img_idx = rng.randrange(len(self.images))
        bezel = rng.choice([0, 0, 2, 4, 6, 8])
        crop = self._random_288(self.images[img_idx], rng)
        tiles = _slice_3x3(crop, bezel_px=bezel, patch_h=self.patch_h)

        u = rng.random()
        if u < 0.50:
            # Positive true adjacent pair
            ia, ib, rot = rng.choice(_ADJ_PAIRS)
            ta = tiles[ia] if rot == 0 else np.rot90(tiles[ia], k=-rot)
            tb = tiles[ib] if rot == 0 else np.rot90(tiles[ib], k=-rot)
            label = 1.0
        elif u < 0.85:
            # Hard negative: same image, wrong neighbor or wrong rotation
            ia, ib, rot = rng.choice(_ADJ_PAIRS)
            ta = tiles[ia] if rot == 0 else np.rot90(tiles[ia], k=-rot)
            if rng.random() < 0.5:
                # Right neighbor, wrong rotation!
                wrong_rot = (rot + rng.choice([1, 2, 3])) % 4
                tb = tiles[ib] if wrong_rot == 0 else np.rot90(tiles[ib], k=-wrong_rot)
            else:
                # Wrong tile from the same image
                other = rng.choice([j for j in range(9) if j != ib and j != ia])
                r2 = rng.randint(0, 3)
                tb = tiles[other] if r2 == 0 else np.rot90(tiles[other], k=-r2)
            label = 0.0
        else:
            # Cross-image negative
            ia = rng.randrange(9)
            r1 = rng.randint(0, 3)
            ta = tiles[ia] if r1 == 0 else np.rot90(tiles[ia], k=-r1)
            img2_idx = (img_idx + rng.randint(1, len(self.images) - 1)) % len(self.images)
            crop2 = self._random_288(self.images[img2_idx], rng)
            tiles2 = _slice_3x3(crop2, bezel_px=bezel, patch_h=self.patch_h)
            ib = rng.randrange(9)
            r2 = rng.randint(0, 3)
            tb = tiles2[ib] if r2 == 0 else np.rot90(tiles2[ib], k=-r2)
            label = 0.0

        # Independent photometric jitter on 55% of samples (forces lighting-robust seam continuation)
        if rng.random() < 0.55:
            ta = _photometric_jitter(ta, rng)
            tb = _photometric_jitter(tb, rng)

        sw = self.strip_w
        joined = np.concatenate([ta[:, -sw:, :], tb[:, :sw, :]], axis=1)  # (H, 2*sw, 3)
        x = joined.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.float32)


def main():
    train_dir = os.path.join(ROOT, 'data', 'picture_cube_train')
    paths = sorted(glob.glob(os.path.join(train_dir, '*.jpg')))
    assert len(paths) >= 40, f'Expected >=40 train images, found {len(paths)}'

    imgs = []
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is not None:
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    random.Random(42).shuffle(imgs)

    val_n = max(12, len(imgs) // 9)
    val_imgs = imgs[:val_n]
    train_imgs = imgs[val_n:]
    print(f'Loaded {len(train_imgs)} train images and {len(val_imgs)} disjoint val images.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepSeamNet(strip_w=32, patch_h=64, pretrained=True).to(device)

    train_ds = SeamPairDataset(train_imgs, length=24000, is_train=True, seed=101)
    val_ds = SeamPairDataset(val_imgs, length=2400, is_train=False, seed=999)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    epochs = 16
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    out_path = os.path.join(ROOT, 'models', 'deep_seam_scorer.pt')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            tr_ok += int(((logits > 0) == (yb > 0.5)).sum().item())
            tr_n += len(yb)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        va_ok = 0
        va_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb)
                va_loss += float(loss.item()) * len(yb)
                va_ok += int(((logits > 0) == (yb > 0.5)).sum().item())
                va_n += len(yb)

        va_acc = va_ok / max(1, va_n)
        tr_acc = tr_ok / max(1, tr_n)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {
                    'model_state': model.state_dict(),
                    'strip_w': 32,
                    'patch_h': 64,
                    'val_acc': best_acc,
                    'epoch': ep,
                },
                out_path,
            )
        if ep in (1, 4, 8, 12, 16) or va_acc == best_acc:
            print(
                f'Epoch {ep:02d}/{epochs} | train_loss={tr_loss/tr_n:.4f} acc={tr_acc*100:.2f}% '
                f'| val_loss={va_loss/va_n:.4f} acc={va_acc*100:.2f}% (best={best_acc*100:.2f}%) '
                f'[{time.time()-t_start:.1f}s]'
            )

    print(f'Saved best DeepSeamNet to {out_path} (val_acc={best_acc*100:.2f}%, elapsed={time.time()-t_start:.1f}s)')


if __name__ == '__main__':
    main()
