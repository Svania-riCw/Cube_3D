#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train CubeFaceRoINet (ConvNeXt-Tiny + Multi-Scale 3x3 RoIAlign Dual-Head)
on domain-randomized synthetic warped Rubik's cube faces + hard-negative patches
(faces with glasses, hair, hands, keyboards, textured clutter).

Saves best checkpoint to models/cube_color_roi_best.pt.
"""

import argparse
import os
import random
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
SCRIPTS_DIR = os.path.join(ROOT_DIR, 'scripts')
for p in (SRC_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_yolo_dataset import (
    _draw_hard_negative_objects,
    _draw_realistic_person,
    _draw_rounded_rect,
    _make_textured_wall,
)
from neural_color_net import (
    DEFAULT_ROI_WEIGHTS,
    IMG_SIZE,
    CubeFaceRoINet,
    preprocess_warped_bgr,
)

# Diverse speedcube palettes in exact FACE_ORDER = ['U'(white), 'R'(red), 'F'(green), 'D'(yellow), 'L'(orange), 'B'(blue)]
# BGR tuples covering GAN, MoYu, fluorescent stickerless, warm matte, dim indoor, and vintage cubes
CUBE_PALETTES_BGR = [
    # 0: Standard GAN / Western bright
    [(232, 232, 230), (42, 42, 205), (58, 175, 55), (38, 218, 238), (36, 128, 232), (195, 82, 32)],
    # 1: Fluorescent stickerless (MoYu RS3M / GAN stickerless)
    [(242, 244, 245), (48, 36, 232), (62, 212, 72), (24, 236, 250), (32, 146, 252), (225, 95, 25)],
    # 2: Classic Qbr / Rubik's muted
    [(218, 222, 226), (34, 38, 190), (50, 152, 44), (32, 205, 226), (26, 114, 230), (178, 72, 28)],
    # 3: Deep glossy speedcube (rich orange/red closer together — hard cases!)
    [(225, 228, 232), (32, 44, 198), (65, 165, 52), (42, 200, 222), (35, 102, 222), (185, 88, 38)],
    # 4: Pastel / soft matte cube
    [(235, 235, 232), (62, 66, 212), (88, 188, 86), (62, 222, 240), (58, 142, 238), (205, 106, 56)],
]


def render_synthetic_warped_face(
    rng,
    np_rng,
    labels_9=None,
    lighting_mode='random',
    jitter_px=10.0,
    allow_finger=True,
    palette_idx=None,
):
    """
    Render a realistic 240x240 Homography-rectified 3x3 cube face with:
      - Black-bordered (65%) or stickerless (35%) geometry
      - Circular GAN-style blue/dark center logo (35% on White/U center, 10% on others)
      - Realistic YOLO 4-corner perspective jitter (±jitter_px)
      - Tough illumination: warm tungsten, cool daylight, directional shadow, specular glare,
        dim indoor light, motion/defocus blur, ISO noise, JPEG artifacts
      - Optional slight finger occlusion on a corner
    Returns: (warped_240_bgr, labels_9_list[int in 0..5])
    """
    S = 240
    palette = CUBE_PALETTES_BGR[palette_idx if palette_idx is not None else rng.randrange(len(CUBE_PALETTES_BGR))]
    stickerless = rng.random() < 0.35

    if labels_9 is None:
        if rng.random() < 0.22:
            c0 = rng.randrange(6)
            labels_9 = [c0] * 9
        else:
            labels_9 = [rng.randrange(6) for _ in range(9)]

    bg_val = rng.randint(12, 36) if not stickerless else rng.randint(36, 68)
    tex = np.full((S, S, 3), bg_val, dtype=np.uint8)
    cell = S // 3  # 80
    margin = rng.randint(2, 4) if stickerless else rng.randint(5, 10)
    corner_r = rng.randint(4, 9) if stickerless else rng.randint(7, 13)

    for idx, cls_id in enumerate(labels_9):
        r, c = divmod(idx, 3)
        base = palette[cls_id]
        col = tuple(int(np.clip(ch + rng.uniform(-9, 9), 0, 255)) for ch in base)
        x1 = c * cell + margin
        y1 = r * cell + margin
        x2 = (c + 1) * cell - margin
        y2 = (r + 1) * cell - margin

        has_logo = (
            idx == 4
            and not stickerless
            and ((cls_id == 0 and rng.random() < 0.55) or (cls_id != 0 and rng.random() < 0.08))
        )
        if has_logo:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rad = (x2 - x1) // 2
            cv2.circle(tex, (cx, cy), rad, col, -1, cv2.LINE_AA)
            logo_col = (
                rng.randint(155, 228),
                rng.randint(70, 135),
                rng.randint(30, 82),
            )
            lrad = max(7, int(rad * rng.uniform(0.42, 0.62)))
            cv2.circle(tex, (cx, cy), lrad, logo_col, max(2, lrad // 5), cv2.LINE_AA)
            cv2.line(tex, (cx - lrad // 2, cy - lrad // 2), (cx + lrad // 2, cy + lrad // 2), logo_col, 3, cv2.LINE_AA)
            cv2.line(tex, (cx - lrad // 2, cy + lrad // 3), (cx + lrad // 2, cy - lrad // 3), logo_col, 3, cv2.LINE_AA)
        else:
            _draw_rounded_rect(tex, x1, y1, x2, y2, corner_r, col)

    # Simulate slight YOLO 4-corner localization jitter via homography perturbation
    if jitter_px > 0.0 and rng.random() < 0.85:
        src = np.array([[0, 0], [S, 0], [S, S], [0, S]], dtype=np.float32)
        dst = src + np_rng.uniform(-jitter_px, jitter_px, size=(4, 2)).astype(np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        border_col = tuple(rng.randint(25, 195) for _ in range(3))
        tex = cv2.warpPerspective(tex, H, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_col)

    # Optional slight finger/thumb edge intrusion (never covering >35% of any sticker interior)
    if allow_finger and rng.random() < 0.22:
        skin = (rng.randint(105, 165), rng.randint(132, 188), rng.randint(168, 225))
        corner = rng.choice([(0, S), (S, S), (0, 0), (S, 0)])
        rad = rng.randint(14, 26)
        cv2.circle(tex, corner, rad, skin, -1, cv2.LINE_AA)

    img = tex.astype(np.float32)

    # Apply domain-specific or randomized illumination
    if lighting_mode == 'random':
        lighting_mode = rng.choices(
            ['neutral', 'warm_tungsten', 'cool_glare', 'dim_shadow', 'mixed'],
            weights=[0.22, 0.24, 0.22, 0.18, 0.14],
        )[0]

    if lighting_mode == 'neutral':
        gains = np.array([rng.uniform(0.94, 1.06), rng.uniform(0.96, 1.04), rng.uniform(0.94, 1.06)], dtype=np.float32)
        alpha = rng.uniform(0.88, 1.12)
        beta = rng.uniform(-10.0, 10.0)
        glare_prob, shadow_prob = 0.25, 0.20
    elif lighting_mode == 'warm_tungsten':
        # Strong warm yellow-orange room lamp (classic Red<->Orange & White<->Yellow killer!)
        gains = np.array([rng.uniform(0.58, 0.78), rng.uniform(0.88, 1.00), rng.uniform(1.10, 1.28)], dtype=np.float32)
        alpha = rng.uniform(0.75, 1.08)
        beta = rng.uniform(-12.0, 14.0)
        glare_prob, shadow_prob = 0.45, 0.45
    elif lighting_mode == 'cool_glare':
        # Cool monitor / fluorescent light + bright glossy specular reflection spot
        gains = np.array([rng.uniform(1.06, 1.24), rng.uniform(0.96, 1.06), rng.uniform(0.80, 0.96)], dtype=np.float32)
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-8.0, 14.0)
        glare_prob, shadow_prob = 0.90, 0.30
    elif lighting_mode == 'dim_shadow':
        # Evening dim lighting + strong uneven directional shadow across the face
        gains = np.array([rng.uniform(0.82, 1.12), rng.uniform(0.88, 1.08), rng.uniform(0.84, 1.14)], dtype=np.float32)
        alpha = rng.uniform(0.46, 0.74)
        beta = rng.uniform(-14.0, 8.0)
        glare_prob, shadow_prob = 0.25, 0.90
    else:  # mixed
        gains = np.array([rng.uniform(0.66, 1.22), rng.uniform(0.88, 1.08), rng.uniform(0.78, 1.24)], dtype=np.float32)
        alpha = rng.uniform(0.55, 1.18)
        beta = rng.uniform(-16.0, 16.0)
        glare_prob, shadow_prob = 0.65, 0.65

    # Uneven directional shadow gradient across the 3x3 face (one side darker than the other!)
    if rng.random() < shadow_prob:
        ang = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / float(S) - 0.5
        proj = xx * np.cos(ang) + yy * np.sin(ang)  # [-0.7, 0.7]
        strength = rng.uniform(0.25, 0.58)
        shade_map = np.clip(1.0 + proj * strength, 0.48, 1.22)
        img *= shade_map[:, :, None]

    img = img * gains * alpha + beta

    # Glossy specular glare spot(s) washing stickers toward white
    if rng.random() < glare_prob:
        n_glare = 2 if rng.random() < 0.35 else 1
        for _ in range(n_glare):
            gx = rng.randint(15, S - 15)
            gy = rng.randint(15, S - 15)
            gr = rng.randint(24, 68)
            yy, xx = np.ogrid[:S, :S]
            gmask = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * (gr ** 2)))
            g_str = rng.uniform(45.0, 125.0)
            img += gmask[:, :, None] * g_str

    img = np.clip(img, 0, 255).astype(np.uint8)

    # Camera blur + ISO noise + JPEG compression
    if rng.random() < 0.16:
        klen = rng.choice([3, 5])
        kern = np.zeros((klen, klen), dtype=np.float32)
        if rng.random() < 0.5:
            kern[klen // 2, :] = 1.0 / klen
        else:
            kern[:, klen // 2] = 1.0 / klen
        img = cv2.filter2D(img, -1, kern)
    elif rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 1.3))

    noise_sigma = rng.uniform(3.0, 11.0) if lighting_mode == 'dim_shadow' else rng.uniform(1.0, 6.5)
    if rng.random() < 0.75:
        img = np.clip(img.astype(np.float32) + np_rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)

    if rng.random() < 0.7:
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(60, 95)])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return img, labels_9


def render_hard_negative_patch(rng, np_rng):
    """Generate a 240x240 non-cube hard-negative crop (human face+glasses+hair, hands, grids, room clutter)."""
    bg = _make_textured_wall(rng, np_rng)
    kind = rng.choices(['face', 'clutter_grid', 'mixed'], weights=[0.50, 0.30, 0.20])[0]
    if kind in ('face', 'mixed'):
        cx = rng.randint(200, 440)
        cy = rng.randint(180, 320)
        _draw_realistic_person(rng, bg, cx=cx, cy=cy, scale=rng.uniform(0.95, 1.55))
        if kind == 'mixed':
            _draw_hard_negative_objects(rng, bg)
        # Crop directly around face / glasses / hair+face boundary!
        sz = rng.randint(150, 290)
        x1 = max(0, min(640 - sz, cx - sz // 2 + rng.randint(-60, 60)))
        y1 = max(0, min(480 - sz, cy - sz // 2 + rng.randint(-50, 50)))
        patch = cv2.resize(bg[y1:y1 + sz, x1:x1 + sz], (240, 240))
    else:
        _draw_hard_negative_objects(rng, bg)
        sz = rng.randint(140, 300)
        x1 = rng.randint(0, 640 - sz)
        y1 = rng.randint(0, 480 - sz)
        patch = cv2.resize(bg[y1:y1 + sz, x1:x1 + sz], (240, 240))

    alpha = rng.uniform(0.50, 1.20)
    beta = rng.uniform(-18.0, 18.0)
    patch = np.clip(patch.astype(np.float32) * alpha + beta + np_rng.normal(0, rng.uniform(1.5, 8.0), patch.shape), 0, 255).astype(np.uint8)
    return patch


class SyntheticCubeFaceDataset(Dataset):
    """On-the-fly domain-randomized warped 3x3 cube + hard-negative dataset."""

    def __init__(self, num_samples=8000, neg_ratio=0.22, base_seed=1000, deterministic=False):
        self.num_samples = num_samples
        self.neg_ratio = neg_ratio
        self.base_seed = base_seed
        self.deterministic = deterministic
        self.epoch = 0

    def set_epoch(self, ep):
        self.epoch = ep

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        seed = self.base_seed + idx if self.deterministic else self.base_seed + self.epoch * 100000 + idx
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        if rng.random() < self.neg_ratio:
            img = render_hard_negative_patch(rng, np_rng)
            x = preprocess_warped_bgr(img)
            return x, torch.full((9,), -100, dtype=torch.long), torch.tensor(0.0, dtype=torch.float32)

        img, labels_9 = render_synthetic_warped_face(rng, np_rng, lighting_mode='random', jitter_px=10.0)
        x = preprocess_warped_bgr(img)
        return x, torch.tensor(labels_9, dtype=torch.long), torch.tensor(1.0, dtype=torch.float32)


def evaluate(model, loader, device):
    model.eval()
    correct_cells = 0
    total_cells = 0
    exact_faces = 0
    total_pos_faces = 0
    neg_correct = 0
    total_neg = 0
    pos_valid_correct = 0

    with torch.no_grad():
        for x, y_col, y_val in loader:
            x = x.to(device, non_blocking=True)
            y_col = y_col.to(device, non_blocking=True)
            y_val = y_val.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                c_logits, v_logits = model(x)
            v_pred = (torch.sigmoid(v_logits) >= 0.5)
            is_pos = (y_val > 0.5)
            is_neg = ~is_pos

            if is_neg.any():
                neg_correct += int((~v_pred[is_neg]).sum().item())
                total_neg += int(is_neg.sum().item())
            if is_pos.any():
                pos_valid_correct += int(v_pred[is_pos].sum().item())
                preds = c_logits[is_pos].argmax(dim=-1)
                targets = y_col[is_pos]
                match = (preds == targets)
                correct_cells += int(match.sum().item())
                total_cells += int(targets.numel())
                exact_faces += int(match.all(dim=-1).sum().item())
                total_pos_faces += int(is_pos.sum().item())

    return {
        'cell_acc': correct_cells / max(1, total_cells),
        'face_exact': exact_faces / max(1, total_pos_faces),
        'pos_valid_acc': pos_valid_correct / max(1, total_pos_faces),
        'neg_reject_acc': neg_correct / max(1, total_neg),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-samples', type=int, default=8000)
    parser.add_argument('--val-samples', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--out', default=DEFAULT_ROI_WEIGHTS)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training CubeFaceRoINet (ConvNeXt-Tiny + 3x3 RoIAlign) on {device}')

    train_ds = SyntheticCubeFaceDataset(num_samples=args.train_samples, neg_ratio=0.22, base_seed=1000, deterministic=False)
    val_ds = SyntheticCubeFaceDataset(num_samples=args.val_samples, neg_ratio=0.22, base_seed=999000, deterministic=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = CubeFaceRoINet(pretrained=True).to(device)

    backbone_params = list(model.stem_to_stage3.parameters()) + list(model.stage4.parameters())
    head_params = list(model.color_head.parameters()) + list(model.valid_head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 1.2e-4, 'weight_decay': 1e-2},
        {'params': head_params, 'lr': 1.0e-3, 'weight_decay': 1e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == 'cuda'))

    ce_loss = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.04)
    bce_loss = nn.BCEWithLogitsLoss()

    best_score = -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t_start = time.time()

    for ep in range(args.epochs):
        train_ds.set_epoch(ep)
        model.train()
        ep_loss = 0.0
        n_steps = 0
        t0 = time.time()

        for x, y_col, y_val in train_loader:
            x = x.to(device, non_blocking=True)
            y_col = y_col.to(device, non_blocking=True)
            y_val = y_val.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                c_logits, v_logits = model(x)
                loss_v = bce_loss(v_logits, y_val)
                pos_mask = y_val > 0.5
                if pos_mask.any():
                    loss_c = ce_loss(c_logits[pos_mask].reshape(-1, 6), y_col[pos_mask].reshape(-1))
                else:
                    loss_c = torch.tensor(0.0, device=device)
                loss = loss_c + 0.6 * loss_v

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        dt = time.time() - t0
        score = metrics['face_exact'] * 0.75 + metrics['neg_reject_acc'] * 0.15 + metrics['pos_valid_acc'] * 0.10
        print(
            f"Epoch {ep + 1:02d}/{args.epochs} ({dt:4.1f}s) | loss={ep_loss / max(1, n_steps):.4f} | "
            f"cell_acc={metrics['cell_acc']*100:.2f}% | face_9/9={metrics['face_exact']*100:.2f}% | "
            f"pos_val={metrics['pos_valid_acc']*100:.2f}% | neg_rej={metrics['neg_reject_acc']*100:.2f}%"
        )
        if score > best_score:
            best_score = score
            torch.save({'model_state_dict': model.state_dict(), 'metrics': metrics, 'epoch': ep + 1}, args.out)

    print(f"Done in {time.time() - t_start:.1f}s! Best weights saved to {args.out} (score={best_score:.4f})")


if __name__ == '__main__':
    main()
