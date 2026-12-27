#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Track A1 Trainer — Synthetic 3D Perspective NOCS + Hand-Occlusion Dataset & Training Script.

Generates 640x480 scenes (resized to 256x256 input + 64x64 exact analytic NOCS & unoccluded mask)
featuring:
  - Arbitrary 3D tumbling poses showing 1, 2, or 3 faces simultaneously (full SO(3) pitch/yaw/roll)
  - Multi-finger gripping hands & overlapping thumbs occluding 0%..45% of cube corners & edges
    (where vis_mask = 0 on fingers so the network learns Hand-Cube Occlusion Segmentation!)
  - Realistic indoor clutter & human face/glasses hard-negative backgrounds (15% empty frames)
  - Photometric domain randomization (warm/cool light, glare, shadows, blur, ISO noise)

Saves best checkpoint to models/cube_nocs_best.pt.
"""

import argparse
import math
import os
import random
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
SCRIPTS_DIR = os.path.join(ROOT_DIR, 'scripts')
for p in (SRC_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from ar_guide import CUBE_HALF_MM
from generate_yolo_dataset import (
    _draw_rounded_rect,
    _make_background,
    _rot_matrix,
)
from nocs_cube_net import (
    CUBE_ROTATIONS_24,
    DEFAULT_NOCS_WEIGHTS,
    NOCS_IN_SIZE,
    NOCS_LOCAL_FACES,
    NOCS_OUT_SIZE,
    CubeNOCSNet,
    preprocess_nocs_bgr,
)
from train_neural_color_net import CUBE_PALETTES_BGR

IMG_W, IMG_H = 640, 480
TEX_SIZE = 150


def canonicalize_cube_pose_camera_frame(R):
    """
    Break the 24-fold octahedral rotational symmetry of a Rubik's Cube uniquely!
    Finds the proper cube rotation Q* in SO(3) (24 elements) that aligns the local
    cube axes as closely as possible to the camera axes (so the face most facing the
    camera is ALWAYS +Z, top-most is +Y, right-most is +X — pitch/yaw/roll in [-45, +45] deg!).
    """
    # Camera looks along +Z in OpenCV (cube front faces -Z toward camera, +Y down, +X right),
    # so target canonical alignment matches local (+X right, -Y down -> +Y up, +Z toward camera -> -Z_cam)!
    R_target = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ], dtype=np.float64)
    best_Q = CUBE_ROTATIONS_24[0]
    best_tr = -1e9
    for Q in CUBE_ROTATIONS_24:
        tr = float(np.trace((R @ Q).T @ R_target))
        if tr > best_tr:
            best_tr = tr
            best_Q = Q
    return R @ best_Q, best_Q


def _render_face_tex_and_nocs(rng, palette, n_loc, u_loc, v_loc, stickerless=False, logo_center=False, shade=1.0):
    """Render both a face RGB texture AND its exact analytical 3D NOCS coordinate texture in [-1, 1]^3."""
    bg_val = rng.randint(14, 34) if not stickerless else rng.randint(36, 64)
    tex = np.full((TEX_SIZE, TEX_SIZE, 3), bg_val, dtype=np.uint8)
    cell = TEX_SIZE // 3
    margin = rng.randint(2, 4) if stickerless else rng.randint(4, 8)
    cr = rng.randint(3, 7) if stickerless else rng.randint(5, 10)
    solid = rng.random() < 0.18
    solid_col = rng.choice(palette)

    for r in range(3):
        for c in range(3):
            base = solid_col if solid else rng.choice(palette)
            col = tuple(int(np.clip((ch + rng.uniform(-10, 10)) * shade, 0, 255)) for ch in base)
            x1, y1 = c * cell + margin, r * cell + margin
            x2, y2 = (c + 1) * cell - margin, (r + 1) * cell - margin
            if logo_center and r == 1 and c == 1:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                rad = (x2 - x1) // 2
                cv2.circle(tex, (cx, cy), rad, tuple(int(np.clip(ch * shade, 0, 255)) for ch in palette[0]), -1, cv2.LINE_AA)
                cv2.circle(tex, (cx, cy), max(4, rad // 2), (185, 95, 45), 2, cv2.LINE_AA)
            else:
                _draw_rounded_rect(tex, x1, y1, x2, y2, cr, col)

    # Exact pixel-wise NOCS coordinate map for this face: P(u, v) = n_loc + u*u_loc + v*v_loc, u,v in [-1, 1]
    lin = np.linspace(-1.0, 1.0, TEX_SIZE, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    nocs_tex = (
        n_loc.astype(np.float32)[None, None, :]
        + uu[:, :, None] * u_loc.astype(np.float32)[None, None, :]
        + vv[:, :, None] * v_loc.astype(np.float32)[None, None, :]
    )
    return tex, nocs_tex


def _draw_occluding_hand(rng, img, vis_mask, cube_pts2d):
    """
    Draw realistic gripping palm + 1 to 3 overlapping fingers/thumb IN FRONT of cube corners/edges,
    zeroing out `vis_mask` wherever fingers cover the cube so CubeNOCSNet learns true Hand-Cube
    Occlusion Segmentation!
    """
    skin_b = rng.randint(95, 165)
    skin_g = min(230, skin_b + rng.randint(18, 42))
    skin_r = min(245, skin_g + rng.randint(16, 42))
    skin = (skin_b, skin_g, skin_r)
    skin_shadow = (max(20, skin_b - 28), max(25, skin_g - 28), max(30, skin_r - 24))

    cx, cy = cube_pts2d.mean(axis=0)
    span = float(max(cube_pts2d[:, 0].max() - cube_pts2d[:, 0].min(), cube_pts2d[:, 1].max() - cube_pts2d[:, 1].min()))
    finger_r = max(10, int(span * rng.uniform(0.08, 0.14)))

    # Pick 1 to 2 sides to grip from (bottom-left, bottom-right, left, right)
    n_hands = 2 if rng.random() < 0.45 else 1
    sides = rng.sample(['left', 'right', 'bottom'], k=n_hands)

    finger_layer = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    for side in sides:
        if side == 'left':
            px = int(cx - span * rng.uniform(0.62, 0.88))
            py = int(cy + span * rng.uniform(0.20, 0.55))
        elif side == 'right':
            px = int(cx + span * rng.uniform(0.62, 0.88))
            py = int(cy + span * rng.uniform(0.20, 0.55))
        else:
            px = int(cx + rng.uniform(-span * 0.25, span * 0.25))
            py = int(cy + span * rng.uniform(0.68, 0.92))

        cv2.ellipse(img, (px, py), (int(span * 0.36), int(span * 0.42)), rng.uniform(-20, 20), 0, 360, skin_shadow, -1, cv2.LINE_AA)
        cv2.ellipse(finger_layer, (px, py), (int(span * 0.36), int(span * 0.42)), rng.uniform(-20, 20), 0, 360, 255, -1)

        # 1 to 2 fingers reaching onto cube corners/edges (covering up to ~20-35% of cube!)
        for _ in range(rng.randint(1, 2)):
            # Target an edge/corner point of the cube, pulled slightly inward
            target = cube_pts2d[rng.randrange(len(cube_pts2d))]
            inward = np.array([cx, cy]) - target
            tip = target + inward * rng.uniform(0.08, 0.34)
            tx, ty = int(tip[0]), int(tip[1])
            cv2.line(img, (px, py), (tx, ty), skin, finger_r * 2, cv2.LINE_AA)
            cv2.circle(img, (tx, ty), finger_r, skin, -1, cv2.LINE_AA)
            cv2.line(finger_layer, (px, py), (tx, ty), 255, finger_r * 2)
            cv2.circle(finger_layer, (tx, ty), finger_r, 255, -1)

    # Zero out visibility mask everywhere fingers occlude the cube!
    vis_mask[finger_layer > 0] = 0


def render_nocs_sample(rng, np_rng, K=None, force_positive=False, force_occlusion=None, exact_face_colors=None, exact_pose=None):
    """
    Render a full 640x480 scene with exact 64x64 NOCS xyz, unoccluded vis_mask, and face_id GT!
    Also returns ground-truth (R, t, K, occlusion_frac) for quantitative evaluation!
    """
    is_neg = (not force_positive) and (rng.random() < 0.14)
    img = _make_background(rng, np_rng, is_hard_neg=is_neg)

    if K is None:
        f = rng.uniform(560.0, 680.0)
        K = np.array([[f, 0.0, IMG_W / 2.0], [0.0, f, IMG_H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    if is_neg:
        nocs_64 = np.zeros((3, NOCS_OUT_SIZE, NOCS_OUT_SIZE), dtype=np.float32)
        mask_64 = np.zeros((NOCS_OUT_SIZE, NOCS_OUT_SIZE), dtype=np.float32)
        fid_64 = np.full((NOCS_OUT_SIZE, NOCS_OUT_SIZE), -100, dtype=np.int64)
        return img, nocs_64, mask_64, fid_64, {'is_pos': False}

    # Sample arbitrary 3D tumbling pose (1, 2, OR 3 faces visible!)
    # AND canonicalize into the symmetry-free camera fundamental domain (breaks 24-fold cube symmetry!)
    if exact_pose is not None:
        R_raw, tvec = exact_pose
        R = R_raw if exact_face_colors is not None else canonicalize_cube_pose_camera_frame(R_raw)[0]
    else:
        for _ in range(25):
            # Sample inside/across full SO(3) and canonicalize to camera fundamental domain!
            pitch = rng.uniform(-55.0, 55.0)
            yaw = rng.uniform(-55.0, 55.0)
            roll = rng.uniform(-45.0, 45.0)
            R_raw = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64) @ _rot_matrix(pitch, yaw, roll)
            R, _ = canonicalize_cube_pose_camera_frame(R_raw)
            tz = rng.uniform(195.0, 390.0)
            max_tx = (tz / K[0, 0]) * (IMG_W * 0.28)
            max_ty = (tz / K[1, 1]) * (IMG_H * 0.25)
            tvec = np.array([[rng.uniform(-max_tx, max_tx)], [rng.uniform(-max_ty, max_ty)], [tz]], dtype=np.float64)
            corners3d = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) * CUBE_HALF_MM
            cam = (corners3d @ R.T) + tvec.ravel()
            u = K[0, 0] * (cam[:, 0] / cam[:, 2]) + K[0, 2]
            v = K[1, 1] * (cam[:, 1] / cam[:, 2]) + K[1, 2]
            if np.all(u >= 15) and np.all(u <= IMG_W - 15) and np.all(v >= 15) and np.all(v <= IMG_H - 15):
                break

    rvec, _ = cv2.Rodrigues(R)
    dist_zero = np.zeros((4, 1), dtype=np.float64)
    cam_pos_local = -(R.T @ tvec).ravel()

    palette = rng.choice(CUBE_PALETTES_BGR)
    stickerless = rng.random() < 0.35
    src_tex = np.array([[0, 0], [TEX_SIZE, 0], [TEX_SIZE, TEX_SIZE], [0, TEX_SIZE]], dtype=np.float32)

    nocs_full = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
    vis_full = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    fid_full = np.full((IMG_H, IMG_W), -100, dtype=np.int32)
    all_pts2d = []

    # Painter's sort visible faces by camera depth
    vis_faces = []
    for fid, (fname, n_loc, u_loc, v_loc) in enumerate(NOCS_LOCAL_FACES):
        face_center = n_loc * CUBE_HALF_MM
        if float(np.dot(n_loc, cam_pos_local - face_center)) > 1.0:
            c_cam = (R @ face_center) + tvec.ravel()
            vis_faces.append((float(c_cam[2]), fid, fname, n_loc, u_loc, v_loc))

    vis_faces.sort(key=lambda x: x[0], reverse=True)
    for _depth, fid, fname, n_loc, u_loc, v_loc in vis_faces:
        c3d = np.array([
            (n_loc - u_loc - v_loc) * CUBE_HALF_MM,
            (n_loc + u_loc - v_loc) * CUBE_HALF_MM,
            (n_loc + u_loc + v_loc) * CUBE_HALF_MM,
            (n_loc - u_loc + v_loc) * CUBE_HALF_MM,
        ], dtype=np.float64)
        pts2d, _ = cv2.projectPoints(c3d, rvec, tvec, K, dist_zero)
        pts2d = pts2d.reshape(4, 2).astype(np.float32)
        all_pts2d.append(pts2d)

        # Lambertian face shading by viewing angle
        cos_th = max(0.2, float(np.dot(n_loc, cam_pos_local / np.linalg.norm(cam_pos_local))))
        shade = 0.68 + 0.36 * cos_th

        if exact_face_colors is not None and fname in exact_face_colors:
            # Render exact GT colors for end-to-end 3D reconstruction evaluation!
            bg_val = 22
            tex = np.full((TEX_SIZE, TEX_SIZE, 3), bg_val, dtype=np.uint8)
            cell = TEX_SIZE // 3
            for idx_c, cid in enumerate(exact_face_colors[fname]):
                rr, cc = divmod(idx_c, 3)
                col = tuple(int(np.clip(ch * shade, 0, 255)) for ch in palette[cid])
                _draw_rounded_rect(tex, cc * cell + 6, rr * cell + 6, (cc + 1) * cell - 6, (rr + 1) * cell - 6, 7, col)
            lin = np.linspace(-1.0, 1.0, TEX_SIZE, dtype=np.float32)
            uu, vv = np.meshgrid(lin, lin)
            nocs_tex = (
                n_loc.astype(np.float32)[None, None, :]
                + uu[:, :, None] * u_loc.astype(np.float32)[None, None, :]
                + vv[:, :, None] * v_loc.astype(np.float32)[None, None, :]
            )
        else:
            tex, nocs_tex = _render_face_tex_and_nocs(
                rng, palette, n_loc, u_loc, v_loc, stickerless=stickerless, logo_center=(fid == 0 and rng.random() < 0.35), shade=shade
            )

        H = cv2.getPerspectiveTransform(src_tex, pts2d)
        w_rgb = cv2.warpPerspective(tex, H, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
        w_nocs = cv2.warpPerspective(nocs_tex, H, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
        fmask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        cv2.fillConvexPoly(fmask, np.round(pts2d).astype(np.int32), 255)
        sel = fmask > 0
        img[sel] = w_rgb[sel]
        nocs_full[sel] = w_nocs[sel]
        vis_full[sel] = 255
        fid_full[sel] = fid

    raw_cube_area = max(1, int(np.sum(vis_full > 0)))
    do_occ = force_occlusion if force_occlusion is not None else (rng.random() < 0.72)
    if do_occ and all_pts2d:
        _draw_occluding_hand(rng, img, vis_full, np.vstack(all_pts2d))
    occ_frac = 1.0 - float(np.sum(vis_full > 0)) / raw_cube_area

    # Photometric randomization
    gains = np.array([rng.uniform(0.76, 1.18), rng.uniform(0.90, 1.08), rng.uniform(0.82, 1.20)], dtype=np.float32)
    alpha = rng.uniform(0.58, 1.18)
    beta = rng.uniform(-18.0, 18.0)
    img = np.clip(img.astype(np.float32) * gains * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 1.1))
    if rng.random() < 0.65:
        img = np.clip(img.astype(np.float32) + np_rng.normal(0, rng.uniform(1.5, 7.0), img.shape), 0, 255).astype(np.uint8)

    # Downsample GT maps cleanly to 64x64 using nearest-neighbor (preserves exact surface NOCS without boundary bleeding!)
    nocs_64 = cv2.resize(nocs_full, (NOCS_OUT_SIZE, NOCS_OUT_SIZE), interpolation=cv2.INTER_NEAREST)
    nocs_64 = np.transpose(nocs_64, (2, 0, 1)).astype(np.float32)
    mask_64 = (cv2.resize(vis_full, (NOCS_OUT_SIZE, NOCS_OUT_SIZE), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
    fid_64 = cv2.resize(fid_full.astype(np.int16), (NOCS_OUT_SIZE, NOCS_OUT_SIZE), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    fid_64[mask_64 < 0.5] = -100

    meta = {'is_pos': True, 'R': R, 'tvec': tvec, 'K': K, 'occ_frac': round(occ_frac, 3), 'num_vis_faces': len(vis_faces)}
    return img, nocs_64, mask_64, fid_64, meta


class SyntheticNOCSDataset(Dataset):
    def __init__(self, num_samples=8000, base_seed=2000, deterministic=False):
        self.num_samples = num_samples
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
        img, nocs_64, mask_64, fid_64, _ = render_nocs_sample(rng, np_rng)
        x, _, _ = preprocess_nocs_bgr(img)
        return (
            x,
            torch.from_numpy(nocs_64),
            torch.from_numpy(mask_64),
            torch.from_numpy(fid_64),
        )


def evaluate(model, loader, device):
    model.eval()
    inter_sum, union_sum = 0.0, 0.0
    nocs_err_sum, nocs_cnt = 0.0, 0.0
    with torch.no_grad():
        for x, y_nocs, y_mask, _ in loader:
            x = x.to(device, non_blocking=True)
            y_nocs = y_nocs.to(device, non_blocking=True)
            y_mask = y_mask.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                p_nocs, p_vis, _ = model(x)
            pred_m = (torch.sigmoid(p_vis[:, 0]) >= 0.5).float()
            inter_sum += float((pred_m * y_mask).sum().item())
            union_sum += float(((pred_m + y_mask) > 0.5).float().sum().item())
            fg = y_mask > 0.5
            if fg.any():
                # 3D Euclidean error in mm (scale [-1, 1] by 28.0 mm)
                diff = (p_nocs.float() - y_nocs) * CUBE_HALF_MM
                dist_mm = torch.linalg.norm(diff, dim=1)
                nocs_err_sum += float(dist_mm[fg].sum().item())
                nocs_cnt += float(fg.sum().item())
    return {
        'mask_iou': inter_sum / max(1.0, union_sum),
        'nocs_3d_err_mm': nocs_err_sum / max(1.0, nocs_cnt),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-samples', type=int, default=8000)
    parser.add_argument('--val-samples', type=int, default=800)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--out', default=DEFAULT_NOCS_WEIGHTS)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training CubeNOCSNet (ResNet18-FPN Dense NOCS + Hand-Occlusion Mask) on {device}')

    train_ds = SyntheticNOCSDataset(args.train_samples, base_seed=2000, deterministic=False)
    val_ds = SyntheticNOCSDataset(args.val_samples, base_seed=888000, deterministic=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = CubeNOCSNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler(enabled=(device.type == 'cuda'))

    bce = nn.BCEWithLogitsLoss()
    ce_face = nn.CrossEntropyLoss(ignore_index=-100)

    best_err = 1e9
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t_start = time.time()

    for ep in range(args.epochs):
        train_ds.set_epoch(ep)
        model.train()
        tot_loss, steps = 0.0, 0
        t0 = time.time()
        for x, y_nocs, y_mask, y_fid in train_loader:
            x = x.to(device, non_blocking=True)
            y_nocs = y_nocs.to(device, non_blocking=True)
            y_mask = y_mask.to(device, non_blocking=True)
            y_fid = y_fid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                p_nocs, p_vis, p_fid = model(x)
                loss_m = bce(p_vis[:, 0], y_mask)
                # Smooth L1 loss on unoccluded cube pixels only!
                fg = y_mask.unsqueeze(1)
                fg_sum = fg.sum().clamp_min(1.0)
                loss_n = (F.smooth_l1_loss(p_nocs, y_nocs, reduction='none', beta=0.05) * fg).sum() / (fg_sum * 3.0)
                loss_f = ce_face(p_fid, y_fid) if (y_fid >= 0).any() else torch.tensor(0.0, device=device)
                loss = 5.0 * loss_n + 1.2 * loss_m + 0.4 * loss_f

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            tot_loss += float(loss.item())
            steps += 1

        scheduler.step()
        m = evaluate(model, val_loader, device)
        print(
            f"Epoch {ep + 1:02d}/{args.epochs} ({time.time() - t0:4.1f}s) | loss={tot_loss/max(1,steps):.4f} | "
            f"mask_IoU={m['mask_iou']*100:.2f}% | nocs_3D_err={m['nocs_3d_err_mm']:.2f} mm"
        )
        if m['nocs_3d_err_mm'] < best_err:
            best_err = m['nocs_3d_err_mm']
            torch.save({'model_state_dict': model.state_dict(), 'metrics': m, 'epoch': ep + 1}, args.out)

    print(f"Done in {time.time() - t_start:.1f}s! Best NOCS weights saved to {args.out} (3D err={best_err:.2f} mm)")


if __name__ == '__main__':
    main()
