#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Domain-Randomized 3D Synthetic Rubik's Cube Dataset Generator for YOLOv8-pose.

Generates 640x480 images with:
  - True 3D perspective projection (front + visible adjacent side faces)
  - Black-body speedcubes (including circular GAN/MoYu-style logo center caps) & stickerless cubes
  - Realistic indoor distractors (wall poster frames, shelves, gradients) & gripping hands/fingers
  - Glossy specular glare, ambient color temperature shifts, blur, noise, and hard-negative samples
  - Exact YOLO-pose labels: bbox + 4 ordered front-face corners (TL, TR, BR, BL)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
import random
import cv2
import numpy as np

IMG_W = 640
IMG_H = 480
TEX_SIZE = 240

# Realistic camera-observed BGR palettes (various speedcube brands & lighting)
PALETTES = [
    # Standard GAN / Western
    [(232, 232, 230), (42, 42, 205), (58, 175, 55), (38, 218, 238), (36, 128, 232), (195, 82, 32)],
    # Bright fluorescent stickerless
    [(242, 244, 245), (50, 38, 235), (60, 210, 70), (25, 235, 250), (35, 145, 252), (225, 95, 25)],
    # Warm indoor muted
    [(195, 210, 224), (48, 56, 182), (65, 145, 72), (50, 195, 215), (48, 110, 205), (160, 88, 45)],
    # Cool daylight / screen-lit
    [(225, 220, 212), (55, 45, 190), (80, 175, 70), (45, 205, 220), (45, 118, 218), (210, 105, 45)],
]


def _rot_matrix(pitch_deg, yaw_deg, roll_deg):
    px, py, pz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(px), -math.sin(px)], [0, math.sin(px), math.cos(px)]], dtype=np.float64)
    ry = np.array([[math.cos(py), 0, math.sin(py)], [0, 1, 0], [-math.sin(py), 0, math.cos(py)]], dtype=np.float64)
    rz = np.array([[math.cos(pz), -math.sin(pz), 0], [math.sin(pz), math.cos(pz), 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _draw_rounded_rect(img, x1, y1, x2, y2, r, color):
    r = max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x2 - r, y2 - r), (x1 + r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _render_face_texture(rng, palette, stickerless=False, logo_center=False, shade=1.0):
    bg_val = rng.randint(14, 34) if not stickerless else rng.randint(35, 65)
    tex = np.full((TEX_SIZE, TEX_SIZE, 3), bg_val, dtype=np.uint8)
    cell = TEX_SIZE // 3
    margin = rng.randint(2, 4) if stickerless else rng.randint(5, 10)
    corner_r = rng.randint(4, 9) if stickerless else rng.randint(7, 13)

    # Pick either a solid face (20%) or random scrambled face (80%)
    solid = rng.random() < 0.20
    solid_col = rng.choice(palette)

    for r in range(3):
        for c in range(3):
            base = solid_col if solid else rng.choice(palette)
            # Subtle per-sticker variation + face diffuse shading
            col = tuple(int(np.clip((ch + rng.uniform(-10, 10)) * shade, 0, 255)) for ch in base)
            x1 = c * cell + margin
            y1 = r * cell + margin
            x2 = (c + 1) * cell - margin
            y2 = (r + 1) * cell - margin

            if logo_center and r == 1 and c == 1:
                # Circular center cap (GAN-like) with geometric blue/dark logo
                white_base = palette[0]
                wcol = tuple(int(np.clip(ch * shade, 0, 255)) for ch in white_base)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                rad = (x2 - x1) // 2
                cv2.circle(tex, (cx, cy), rad, wcol, -1, cv2.LINE_AA)
                logo_col = (
                    int(np.clip(rng.randint(155, 225) * shade, 0, 255)),
                    int(np.clip(rng.randint(75, 135) * shade, 0, 255)),
                    int(np.clip(rng.randint(35, 85) * shade, 0, 255)),
                )
                lrad = max(6, int(rad * rng.uniform(0.45, 0.62)))
                cv2.circle(tex, (cx, cy), lrad, logo_col, max(2, lrad // 5), cv2.LINE_AA)
                cv2.line(tex, (cx - lrad // 2, cy - lrad // 2), (cx + lrad // 2, cy + lrad // 2), logo_col, 3, cv2.LINE_AA)
                cv2.line(tex, (cx - lrad // 2, cy + lrad // 3), (cx + lrad // 2, cy - lrad // 3), logo_col, 3, cv2.LINE_AA)
            else:
                _draw_rounded_rect(tex, x1, y1, x2, y2, corner_r, col)

    # Optional subtle glossy specular glare on face
    if rng.random() < 0.55:
        gx = rng.randint(20, TEX_SIZE - 20)
        gy = rng.randint(20, TEX_SIZE - 20)
        gr = rng.randint(25, 70)
        yy, xx = np.ogrid[:TEX_SIZE, :TEX_SIZE]
        gmask = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * (gr ** 2)))
        strength = rng.uniform(22.0, 70.0)
        tex = np.clip(tex.astype(np.float32) + gmask[:, :, None] * strength, 0, 255).astype(np.uint8)

    return tex


def _make_background(rng):
    # Base wall gradient
    c1 = np.array([rng.randint(35, 215) for _ in range(3)], dtype=np.float32)
    c2 = np.clip(c1 + np.array([rng.randint(-45, 45) for _ in range(3)]), 20, 235)
    t = np.linspace(0, 1, IMG_W, dtype=np.float32)[None, :, None]
    bg = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    bg = np.repeat(bg, IMG_H, axis=0)

    # Indoor wooden shelf / stripes / wall posters (hard-negative rectangles!)
    for _ in range(rng.randint(2, 6)):
        x1 = rng.randint(-40, IMG_W - 40)
        y1 = rng.randint(-40, IMG_H - 40)
        w = rng.randint(50, 240)
        h = rng.randint(40, 220)
        col = tuple(rng.randint(25, 220) for _ in range(3))
        cv2.rectangle(bg, (x1, y1), (x1 + w, y1 + h), col, -1)
        if rng.random() < 0.5:
            cv2.rectangle(bg, (x1, y1), (x1 + w, y1 + h), (rng.randint(15, 60),) * 3, rng.randint(2, 6))

    # Occasional bookshelf grid or checkerboard distractor
    if rng.random() < 0.45:
        sx = rng.randint(0, IMG_W - 150)
        sy = rng.randint(0, IMG_H - 150)
        step = rng.randint(24, 55)
        lcol = tuple(rng.randint(30, 120) for _ in range(3))
        for k in range(5):
            cv2.line(bg, (sx + k * step, sy), (sx + k * step, sy + 4 * step), lcol, rng.randint(2, 5))
            cv2.line(bg, (sx, sy + k * step), (sx + 4 * step, sy + k * step), lcol, rng.randint(2, 5))

    # Occasional skin-toned face/shirt region in background
    if rng.random() < 0.55:
        skin = (rng.randint(115, 165), rng.randint(135, 185), rng.randint(165, 218))
        cx = rng.randint(140, IMG_W - 140)
        cy = rng.randint(140, IMG_H - 120)
        cv2.ellipse(bg, (cx, cy), (rng.randint(55, 95), rng.randint(75, 120)), rng.uniform(-10, 10), 0, 360, skin, -1)
        shirt = tuple(rng.randint(20, 110) for _ in range(3))
        cv2.ellipse(bg, (cx, cy + 165), (rng.randint(120, 180), rng.randint(85, 125)), 0, 0, 360, shirt, -1)

    if rng.random() < 0.7:
        k = rng.choice([3, 5, 7])
        bg = cv2.GaussianBlur(bg, (k, k), 0)
    return bg


def _draw_gripping_hand(rng, img, front_pts):
    """Draw a synthetic hand/fingers behind or slightly gripping the cube edges."""
    skin_base = np.array([rng.randint(115, 168), rng.randint(140, 190), rng.randint(172, 224)], dtype=np.int32)
    side = rng.choice(['left', 'right', 'bottom'])
    cx, cy = front_pts.mean(axis=0)
    span = float(np.linalg.norm(front_pts[1] - front_pts[0]))
    finger_r = max(8, int(span * rng.uniform(0.08, 0.14)))

    if side == 'left':
        palm_x = int(cx - span * 0.78)
        palm_y = int(cy + span * 0.35)
        cv2.ellipse(img, (palm_x, palm_y), (int(span * 0.42), int(span * 0.55)), rng.uniform(-15, 15), 0, 360, tuple(int(v) for v in skin_base), -1, cv2.LINE_AA)
        # Thumb slightly overlapping bottom-left edge
        if rng.random() < 0.65:
            p_bl = front_pts[3]
            tip = (int(p_bl[0] + rng.uniform(-4, span * 0.14)), int(p_bl[1] - rng.uniform(0, span * 0.15)))
            cv2.line(img, (palm_x, palm_y), tip, tuple(int(v) for v in np.clip(skin_base - 8, 0, 255)), finger_r * 2, cv2.LINE_AA)
    elif side == 'right':
        palm_x = int(cx + span * 0.78)
        palm_y = int(cy + span * 0.35)
        cv2.ellipse(img, (palm_x, palm_y), (int(span * 0.42), int(span * 0.55)), rng.uniform(-15, 15), 0, 360, tuple(int(v) for v in skin_base), -1, cv2.LINE_AA)
        if rng.random() < 0.65:
            p_br = front_pts[2]
            tip = (int(p_br[0] - rng.uniform(-4, span * 0.14)), int(p_br[1] - rng.uniform(0, span * 0.15)))
            cv2.line(img, (palm_x, palm_y), tip, tuple(int(v) for v in np.clip(skin_base - 8, 0, 255)), finger_r * 2, cv2.LINE_AA)
    else:
        palm_x = int(cx + rng.uniform(-span * 0.2, span * 0.2))
        palm_y = int(cy + span * 0.85)
        cv2.ellipse(img, (palm_x, palm_y), (int(span * 0.5), int(span * 0.35)), 0, 0, 360, tuple(int(v) for v in skin_base), -1, cv2.LINE_AA)


def _generate_one(args):
    idx, split, out_dir, seed = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    img = _make_background(rng)
    img_path = os.path.join(out_dir, 'images', split, f'cube_{idx:05d}.jpg')
    lbl_path = os.path.join(out_dir, 'labels', split, f'cube_{idx:05d}.txt')

    # 10% hard-negative background-only samples (no cube)
    if rng.random() < 0.10:
        if rng.random() < 0.6:
            noise = np_rng.normal(0, rng.uniform(2, 7), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(img_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(72, 95)])
        with open(lbl_path, 'w') as f:
            f.write('')
        return

    # 3D cube vertices: half-size = 1.0 -> cube spans [-1, +1]^3
    # Front face (+Z in cube space, facing camera at -Z looking along +Z):
    # Let camera look along +Z, so camera is at origin (0,0,0), cube center is at (tx, ty, tz > 0),
    # and front face facing camera is z_local = -1 (outward normal = (0, 0, -1))!
    # In image coords (+X right, +Y down, +Z forward):
    #   TL = (-1, -1, -1), TR = (+1, -1, -1), BR = (+1, +1, -1), BL = (-1, +1, -1)
    fx = rng.uniform(520.0, 740.0)
    fy = fx
    cx, cy = IMG_W / 2.0, IMG_H / 2.0

    # Sample pose until all 4 front corners are nicely inside frame
    for _ in range(30):
        pitch = rng.uniform(-30.0, 30.0)
        yaw = rng.uniform(-30.0, 30.0)
        roll = rng.uniform(-32.0, 32.0)
        R = _rot_matrix(pitch, yaw, roll)

        tz = rng.uniform(4.4, 13.5)
        max_tx = (tz / fx) * (IMG_W * 0.34)
        max_ty = (tz / fy) * (IMG_H * 0.32)
        tx = rng.uniform(-max_tx, max_tx)
        ty = rng.uniform(-max_ty, max_ty)
        T = np.array([tx, ty, tz], dtype=np.float64)

        def project(pts3d):
            cam = (pts3d @ R.T) + T
            u = fx * (cam[:, 0] / cam[:, 2]) + cx
            v = fy * (cam[:, 1] / cam[:, 2]) + cy
            return np.stack([u, v], axis=1).astype(np.float32), cam

        front_3d = np.array([
            [-1.0, -1.0, -1.0],  # TL
            [ 1.0, -1.0, -1.0],  # TR
            [ 1.0,  1.0, -1.0],  # BR
            [-1.0,  1.0, -1.0],  # BL
        ], dtype=np.float64)
        front_2d, _ = project(front_3d)

        span = float(np.linalg.norm(front_2d[1] - front_2d[0]))
        if (
            78.0 <= span <= 310.0
            and np.all(front_2d[:, 0] >= 12) and np.all(front_2d[:, 0] <= IMG_W - 12)
            and np.all(front_2d[:, 1] >= 12) and np.all(front_2d[:, 1] <= IMG_H - 12)
        ):
            break

    # Draw hand behind cube half the time
    if rng.random() < 0.45:
        _draw_gripping_hand(rng, img, front_2d)

    # All 6 faces of cube (TL, TR, BR, BL in face texture space, outward normal)
    cube_faces = [
        ('front',  np.array([[-1,-1,-1],[ 1,-1,-1],[ 1, 1,-1],[-1, 1,-1]], dtype=np.float64), np.array([0, 0,-1.0]), 1.00),
        ('right',  np.array([[ 1,-1,-1],[ 1,-1, 1],[ 1, 1, 1],[ 1, 1,-1]], dtype=np.float64), np.array([1, 0, 0.0]), 0.80),
        ('left',   np.array([[-1,-1, 1],[-1,-1,-1],[-1, 1,-1],[-1, 1, 1]], dtype=np.float64), np.array([-1,0, 0.0]), 0.80),
        ('top',    np.array([[-1,-1, 1],[ 1,-1, 1],[ 1,-1,-1],[-1,-1,-1]], dtype=np.float64), np.array([0,-1, 0.0]), 0.92),
        ('bottom', np.array([[-1, 1,-1],[ 1, 1,-1],[ 1, 1, 1],[-1, 1, 1]], dtype=np.float64), np.array([0, 1, 0.0]), 0.72),
    ]

    palette = rng.choice(PALETTES)
    stickerless = rng.random() < 0.35
    src_tex = np.array([[0, 0], [TEX_SIZE, 0], [TEX_SIZE, TEX_SIZE], [0, TEX_SIZE]], dtype=np.float32)

    all_visible_pts = []
    visible_faces = []
    for fname, pts3d, normal, shade in cube_faces:
        pts2d, cam_pts = project(pts3d)
        world_n = R @ normal
        face_center = cam_pts.mean(axis=0)
        # Camera at origin looks toward face_center -> visible if dot(world_n, -face_center) > 0
        if float(np.dot(world_n, -face_center)) > 0.05:
            depth = float(face_center[2])
            visible_faces.append((depth, fname, pts2d, shade))
            all_visible_pts.append(pts2d)

    # Painter's sort: draw side faces (farther) before front face
    visible_faces.sort(key=lambda item: item[0], reverse=True)
    for _depth, fname, pts2d, shade in visible_faces:
        has_logo = (fname == 'front') and (not stickerless) and (rng.random() < 0.35)
        tex = _render_face_texture(rng, palette, stickerless=stickerless, logo_center=has_logo, shade=shade)
        H = cv2.getPerspectiveTransform(src_tex, pts2d)
        warped = cv2.warpPerspective(tex, H, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
        mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(pts2d).astype(np.int32), 255, cv2.LINE_AA)
        img = np.where(mask[:, :, None] > 0, warped, img)

    # Optional slight finger overlap in front of bottom/side edge (25% chance)
    if rng.random() < 0.25:
        skin = (rng.randint(115, 165), rng.randint(138, 186), rng.randint(170, 220))
        corner_idx = rng.choice([2, 3])
        pt = front_2d[corner_idx]
        dx = -1 if corner_idx == 2 else 1
        rad = max(7, int(span * rng.uniform(0.06, 0.11)))
        cv2.circle(img, (int(pt[0] + dx * rad * 0.4), int(pt[1] + rad * 0.3)), rad, skin, -1, cv2.LINE_AA)

    # Global photometric domain randomization (color temp + brightness + blur + noise)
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

    # Compute tight bbox around all visible cube vertices
    all_pts = np.vstack(all_visible_pts)
    x1 = float(np.clip(all_pts[:, 0].min(), 0, IMG_W))
    y1 = float(np.clip(all_pts[:, 1].min(), 0, IMG_H))
    x2 = float(np.clip(all_pts[:, 0].max(), 0, IMG_W))
    y2 = float(np.clip(all_pts[:, 1].max(), 0, IMG_H))

    bw = (x2 - x1) / IMG_W
    bh = (y2 - y1) / IMG_H
    bcx = ((x1 + x2) / 2.0) / IMG_W
    bcy = ((y1 + y2) / 2.0) / IMG_H

    # 4 ordered keypoints: TL(0), TR(1), BR(2), BL(3)
    kps = []
    for px, py in front_2d:
        kps.extend([
            f'{float(np.clip(px / IMG_W, 0.0, 1.0)):.6f}',
            f'{float(np.clip(py / IMG_H, 0.0, 1.0)):.6f}',
            '2',
        ])

    line = f'0 {bcx:.6f} {bcy:.6f} {bw:.6f} {bh:.6f} ' + ' '.join(kps) + '\n'
    with open(lbl_path, 'w') as f:
        f.write(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='datasets/cube_pose')
    parser.add_argument('--train', type=int, default=2400)
    parser.add_argument('--val', type=int, default=300)
    parser.add_argument('--workers', type=int, default=max(4, os.cpu_count() or 4))
    args = parser.parse_args()

    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    jobs = []
    for i in range(args.train):
        jobs.append((i, 'train', args.out, 10000 + i))
    for i in range(args.val):
        jobs.append((i, 'val', args.out, 90000 + i))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_generate_one, jobs, chunksize=32))

    yaml_path = os.path.join(args.out, 'data.yaml')
    abs_out = os.path.abspath(args.out)
    with open(yaml_path, 'w') as f:
        f.write(
            f'path: {abs_out}\n'
            f'train: images/train\n'
            f'val: images/val\n'
            f'kpt_shape: [4, 3]\n'
            f'flip_idx: [1, 0, 3, 2]\n'
            f'names:\n'
            f'  0: rubiks_cube\n'
        )
    print(f'Generated {args.train} train + {args.val} val images at {abs_out}')


if __name__ == '__main__':
    main()
