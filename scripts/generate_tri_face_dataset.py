#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Domain-Randomized 3-Face Isometric Rubik's Cube Dataset Generator for 7-Keypoint YOLOv8-pose.

Canonical 7 visible vertices of cube [-1, +1]^3 viewed from the (+X, +Y, +Z) octant:
  v0 (Center Y-junction): (+1, +1, +1)
  v1 (Top-Back apex):     (-1, +1, -1)
  v2 (Top-Right):         (+1, +1, -1)
  v3 (Bottom-Right):      (+1, -1, -1)
  v4 (Bottom-Front apex): (+1, -1, +1)
  v5 (Bottom-Left):       (-1, -1, +1)
  v6 (Top-Left):          (-1, +1, +1)

The 3 visible faces are directly extracted from these 7 vertices:
  - TOP face:        [v1, v2, v0, v6]
  - LEFT-FRONT face: [v6, v0, v4, v5]
  - RIGHT-FRONT face:[v0, v2, v3, v4]

Horizontal flip symmetry: flip_idx = [0, 1, 6, 5, 4, 3, 2].
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
import random
import cv2
import numpy as np

from generate_yolo_dataset import (
    IMG_H,
    IMG_W,
    PALETTES,
    TEX_SIZE,
    _make_background,
    _render_face_texture,
)

# 7 visible vertices in standard right-handed cube space (+X right-front, +Y up, +Z left-front)
VERTS_7_3D = np.array([
    [ 1.0,  1.0,  1.0],  # v0: center Y-junction
    [-1.0,  1.0, -1.0],  # v1: top-back apex
    [ 1.0,  1.0, -1.0],  # v2: top-right
    [ 1.0, -1.0, -1.0],  # v3: bottom-right
    [ 1.0, -1.0,  1.0],  # v4: bottom-front apex
    [-1.0, -1.0,  1.0],  # v5: bottom-left
    [-1.0,  1.0,  1.0],  # v6: top-left
], dtype=np.float64)

# Face vertex index quads in (TL, TR, BR, BL) order
TRIFACE_QUADS = [
    ('top',   [1, 2, 0, 6], 1.05),
    ('left',  [6, 0, 4, 5], 0.94),
    ('right', [0, 2, 3, 4], 0.80),
]


def _look_at_rotation(cam_pos, roll_deg=0.0):
    """Build world-to-camera rotation matrix R (OpenCV convention: +X right, +Y down, +Z forward)."""
    forward = -cam_pos / np.linalg.norm(cam_pos)  # from camera toward origin
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)

    R = np.vstack([right, down, forward])
    if abs(roll_deg) > 1e-4:
        rad = math.radians(roll_deg)
        rz = np.array([
            [ math.cos(rad), -math.sin(rad), 0.0],
            [ math.sin(rad),  math.cos(rad), 0.0],
            [ 0.0,            0.0,           1.0],
        ], dtype=np.float64)
        R = rz @ R
    return R


def _draw_hand_under_cube(rng, img, pts2d):
    """Draw realistic hand / fingers gripping bottom/side edges of the isometric cube."""
    skin = (rng.randint(112, 168), rng.randint(136, 188), rng.randint(168, 222))
    v4 = pts2d[4]
    v3 = pts2d[3]
    v5 = pts2d[5]
    span = float(np.linalg.norm(pts2d[2] - pts2d[6]))
    r_f = max(7, int(span * rng.uniform(0.06, 0.11)))

    # Palm below bottom apex v4
    palm_cx = int(v4[0] + rng.uniform(-span * 0.25, span * 0.25))
    palm_cy = int(v4[1] + span * rng.uniform(0.32, 0.55))
    cv2.ellipse(img, (palm_cx, palm_cy), (int(span * 0.42), int(span * 0.30)), rng.uniform(-20, 20), 0, 360, skin, -1, cv2.LINE_AA)

    # Fingers reaching toward bottom-left (v5) and bottom-right (v3)
    for target in (v3, v5):
        if rng.random() < 0.7:
            tip = (int(target[0] + rng.uniform(-6, 6)), int(target[1] + rng.uniform(-4, 12)))
            cv2.line(img, (palm_cx, palm_cy), tip, skin, r_f * 2, cv2.LINE_AA)


def _generate_one(args):
    idx, split, out_dir, seed = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    img = _make_background(rng)
    img_path = os.path.join(out_dir, 'images', split, f'tri_{idx:05d}.jpg')
    lbl_path = os.path.join(out_dir, 'labels', split, f'tri_{idx:05d}.txt')

    # 10% hard-negative background-only images
    if rng.random() < 0.10:
        if rng.random() < 0.6:
            noise = np_rng.normal(0, rng.uniform(2, 7), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(img_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(72, 95)])
        with open(lbl_path, 'w') as f:
            f.write('')
        return

    fx = rng.uniform(540.0, 740.0)
    fy = fx
    cx, cy = IMG_W / 2.0, IMG_H / 2.0

    # Sample isometric viewpoint in (+X, +Y, +Z) octant so all 3 faces are clearly visible
    for _ in range(35):
        azim_deg = rng.uniform(24.0, 66.0)   # 45 deg = symmetric left/right faces
        elev_deg = rng.uniform(20.0, 52.0)   # ~35.26 deg = true isometric
        roll_deg = rng.uniform(-22.0, 22.0)
        dist = rng.uniform(5.2, 13.5)

        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        cam_pos = np.array([
            dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
            dist * math.cos(el) * math.sin(az),
        ], dtype=np.float64)

        R = _look_at_rotation(cam_pos, roll_deg=roll_deg)
        # Translate cube slightly off-center in camera frame
        shift_x = rng.uniform(-0.30, 0.30) * (dist / fx) * IMG_W
        shift_y = rng.uniform(-0.28, 0.28) * (dist / fy) * IMG_H
        tvec = -R @ cam_pos + np.array([shift_x, shift_y, 0.0], dtype=np.float64)

        cam_pts = (VERTS_7_3D @ R.T) + tvec
        u = fx * (cam_pts[:, 0] / cam_pts[:, 2]) + cx
        v = fy * (cam_pts[:, 1] / cam_pts[:, 2]) + cy
        pts2d = np.stack([u, v], axis=1).astype(np.float32)

        w_span = float(pts2d[:, 0].max() - pts2d[:, 0].min())
        h_span = float(pts2d[:, 1].max() - pts2d[:, 1].min())
        if (
            95.0 <= w_span <= 380.0
            and 95.0 <= h_span <= 360.0
            and np.all(pts2d[:, 0] >= 10) and np.all(pts2d[:, 0] <= IMG_W - 10)
            and np.all(pts2d[:, 1] >= 10) and np.all(pts2d[:, 1] <= IMG_H - 10)
        ):
            # Verify all 3 face quads have healthy area (no degenerate sliver face)
            areas = [
                float(cv2.contourArea(pts2d[q].astype(np.int32)))
                for _, q, _ in TRIFACE_QUADS
            ]
            if min(areas) >= 1200.0:
                break

    if rng.random() < 0.55:
        _draw_hand_under_cube(rng, img, pts2d)

    palette = rng.choice(PALETTES)
    stickerless = rng.random() < 0.35
    logo_face = rng.choice(['top', 'left', 'right', None, None]) if not stickerless else None
    src_tex = np.array([[0, 0], [TEX_SIZE, 0], [TEX_SIZE, TEX_SIZE], [0, TEX_SIZE]], dtype=np.float32)

    for fname, q_idx, shade in TRIFACE_QUADS:
        quad = pts2d[q_idx]
        tex = _render_face_texture(
            rng,
            palette,
            stickerless=stickerless,
            logo_center=(fname == logo_face),
            shade=shade,
        )
        H = cv2.getPerspectiveTransform(src_tex, quad)
        warped = cv2.warpPerspective(tex, H, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
        mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255, cv2.LINE_AA)
        img = np.where(mask[:, :, None] > 0, warped, img)

    # Occasional partial finger gripping bottom corner in foreground (30%)
    if rng.random() < 0.30:
        skin = (rng.randint(112, 166), rng.randint(136, 188), rng.randint(168, 222))
        grip_v = pts2d[rng.choice([3, 4, 5])]
        rad = max(7, int(w_span * rng.uniform(0.05, 0.09)))
        cv2.circle(img, (int(grip_v[0]), int(grip_v[1] + rad * 0.25)), rad, skin, -1, cv2.LINE_AA)

    # Photometric domain randomization
    temp_gains = np.array([rng.uniform(0.86, 1.15), rng.uniform(0.92, 1.08), rng.uniform(0.88, 1.15)], dtype=np.float32)
    alpha = rng.uniform(0.82, 1.18)
    beta = rng.uniform(-18.0, 18.0)
    img = np.clip(img.astype(np.float32) * temp_gains * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 1.1))
    if rng.random() < 0.65:
        noise = np_rng.normal(0, rng.uniform(1.5, 6.5), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(70, 95)])

    x1 = float(np.clip(pts2d[:, 0].min(), 0, IMG_W))
    y1 = float(np.clip(pts2d[:, 1].min(), 0, IMG_H))
    x2 = float(np.clip(pts2d[:, 0].max(), 0, IMG_W))
    y2 = float(np.clip(pts2d[:, 1].max(), 0, IMG_H))

    bw = (x2 - x1) / IMG_W
    bh = (y2 - y1) / IMG_H
    bcx = ((x1 + x2) / 2.0) / IMG_W
    bcy = ((y1 + y2) / 2.0) / IMG_H

    kps = []
    for px, py in pts2d:
        kps.extend([
            f'{float(np.clip(px / IMG_W, 0.0, 1.0)):.6f}',
            f'{float(np.clip(py / IMG_H, 0.0, 1.0)):.6f}',
            '2',
        ])

    with open(lbl_path, 'w') as f:
        f.write(f'0 {bcx:.6f} {bcy:.6f} {bw:.6f} {bh:.6f} ' + ' '.join(kps) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='datasets/cube_triface')
    parser.add_argument('--train', type=int, default=2800)
    parser.add_argument('--val', type=int, default=300)
    parser.add_argument('--workers', type=int, default=max(4, os.cpu_count() or 4))
    args = parser.parse_args()

    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    jobs = [(i, 'train', args.out, 30000 + i) for i in range(args.train)]
    jobs += [(i, 'val', args.out, 95000 + i) for i in range(args.val)]

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_generate_one, jobs, chunksize=32))

    yaml_path = os.path.join(args.out, 'data.yaml')
    abs_out = os.path.abspath(args.out)
    with open(yaml_path, 'w') as f:
        f.write(
            f'path: {abs_out}\n'
            f'train: images/train\n'
            f'val: images/val\n'
            f'kpt_shape: [7, 3]\n'
            f'flip_idx: [0, 1, 6, 5, 4, 3, 2]\n'
            f'names:\n'
            f'  0: rubiks_cube_3face\n'
        )
    print(f'Generated {args.train} train + {args.val} val 3-face 7-keypoint images at {abs_out}')


if __name__ == '__main__':
    main()
