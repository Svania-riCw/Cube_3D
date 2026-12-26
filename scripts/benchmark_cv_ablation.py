#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Quantitative CV Ablation & Benchmark Suite for Cube 3D.

Produces reproducible experimental data & publication-ready figures in reports/:
  1. Detection Ablation: Classical OpenCV (Canny + 3x3 Contours) vs YOLOv8n-pose (GPU)
     across 300 validation images (recall, corner error, false positives, FPS).
  2. Color Classification Ablation: Greedy RGB vs Greedy CIE Lab (CIEDE2000) vs
     White-Patch + 6x9 Hungarian Global Assignment across 3 lighting domains
     (per-sticker accuracy, whole-cube 54/54 exact match, Red/Orange confusion rate).
  3. 3D Geometry Benchmarks:
     - 4^6 Geometric CSP + Group Theory Orientation Alignment (100 random cubes)
     - solvePnP (IPPE_SQUARE) 6DoF Pose Accuracy under realistic corner noise (150 poses)
  4. Real-World 3D AR Move Arrow Projection Showcase on GAN cube image.
"""

import glob
import json
import math
import os
import random
import sys
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ar_guide import (
    FRONT_FACE_3D,
    draw_ar_overlay,
    estimate_cube_pose,
    load_camera_intrinsics,
)
from color_solver import solve_global_colors
from cube_model import FACE_ORDER, generate_scramble
from cube_topology import rotate_grid_3x3
from cv_engine import CameraScanner
from helpers import bgr2lab, ciede2000
from orientation_solver import solve_face_orientations


def run_exp1_detection_ablation(val_dir, weights_path):
    """Compare Classical OpenCV Canny+Contours vs YOLOv8n-pose on the 300-image val set."""
    scanner = CameraScanner()
    yolo = YOLO(weights_path)
    device = 0 if torch.cuda.is_available() else 'cpu'
    # Warmup GPU
    yolo.predict(np.zeros((480, 640, 3), dtype=np.uint8), imgsz=640, conf=0.45, device=device, verbose=False)

    img_paths = sorted(glob.glob(os.path.join(val_dir, 'images', 'val', '*.jpg')))

    stats = {
        'opencv': {'tp': 0, 'fp': 0, 'pos': 0, 'neg': 0, 'errs': [], 'ms': []},
        'yolo':   {'tp': 0, 'fp': 0, 'pos': 0, 'neg': 0, 'errs': [], 'ms': []},
    }

    for p in img_paths:
        lp = p.replace('/images/', '/labels/').replace('.jpg', '.txt')
        txt = open(lp).read().strip()
        im = cv2.imread(p)
        h, w = im.shape[:2]
        is_pos = bool(txt)
        gt_kps = None
        if is_pos:
            parts = list(map(float, txt.split()))
            gt_kps = np.array([[parts[5 + k * 3] * w, parts[5 + k * 3 + 1] * h] for k in range(4)], dtype=np.float32)

        # --- Classical OpenCV ---
        t0 = time.perf_counter()
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        dilated = cv2.dilate(
            cv2.Canny(cv2.blur(gray, (3, 3)), 30, 60, 3),
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
        )
        contours, _rec = scanner._find_contours(dilated)
        ocv_ms = (time.perf_counter() - t0) * 1000.0
        stats['opencv']['ms'].append(ocv_ms)
        if is_pos:
            stats['opencv']['pos'] += 1
            if len(contours) == 9:
                _, quad = scanner._compute_homography_warp(im, contours)
                stats['opencv']['tp'] += 1
                stats['opencv']['errs'].extend(np.linalg.norm(quad - gt_kps, axis=1).tolist())
        else:
            stats['opencv']['neg'] += 1
            if len(contours) == 9:
                stats['opencv']['fp'] += 1

        # --- YOLOv8n-pose ---
        t0 = time.perf_counter()
        res = yolo.predict(im, imgsz=640, conf=0.45, device=device, verbose=False)[0]
        y_ms = (time.perf_counter() - t0) * 1000.0
        stats['yolo']['ms'].append(y_ms)
        has_y = res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None
        if is_pos:
            stats['yolo']['pos'] += 1
            if has_y:
                best_i = int(res.boxes.conf.argmax().item())
                kps = res.keypoints.xy[best_i].cpu().numpy()[:4].astype(np.float32)
                stats['yolo']['tp'] += 1
                stats['yolo']['errs'].extend(np.linalg.norm(kps - gt_kps, axis=1).tolist())
        else:
            stats['yolo']['neg'] += 1
            if has_y:
                stats['yolo']['fp'] += 1

    out = {}
    for name, s in stats.items():
        mean_ms = float(np.mean(s['ms'][5:])) if len(s['ms']) > 5 else float(np.mean(s['ms']))
        out[name] = {
            'recall_pct': round(100.0 * s['tp'] / max(1, s['pos']), 2),
            'fp_rate_pct': round(100.0 * s['fp'] / max(1, s['neg']), 2),
            'mean_corner_err_px': round(float(np.mean(s['errs'])), 2) if s['errs'] else -1.0,
            'median_corner_err_px': round(float(np.median(s['errs'])), 2) if s['errs'] else -1.0,
            'latency_ms': round(mean_ms, 2),
            'fps': round(1000.0 / max(0.1, mean_ms), 1),
            'tp': s['tp'],
            'pos': s['pos'],
            'fp': s['fp'],
            'neg': s['neg'],
        }
    return out


def run_exp2_color_ablation(n_cubes=80):
    """
    Compare 3 color classification methods across 3 lighting domains:
      A) Greedy RGB Euclidean (against calibrated/center anchors)
      B) Greedy CIE Lab (CIEDE2000)
      C) White-Patch + 6x9 Hungarian Global Assignment
    """
    domains = {
        'Neutral': {
            'base': {'U': (228, 230, 232), 'R': (42, 46, 205), 'F': (65, 175, 58), 'D': (38, 218, 236), 'L': (40, 118, 230), 'B': (205, 86, 35)},
            'noise_std': 10.0,
            'glare_prob': 0.12,
        },
        'Warm Tungsten': {
            'base': {'U': (172, 208, 238), 'R': (38, 56, 196), 'F': (58, 162, 72), 'D': (36, 202, 232), 'L': (42, 92, 212), 'B': (168, 92, 48)},
            'noise_std': 13.0,
            'glare_prob': 0.22,
        },
        'Cool + Glare': {
            'base': {'U': (236, 224, 212), 'R': (58, 52, 188), 'F': (88, 172, 74), 'D': (55, 204, 218), 'L': (52, 96, 208), 'B': (218, 112, 48)},
            'noise_std': 13.5,
            'glare_prob': 0.25,
        },
    }

    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    results = {}

    for dname, cfg in domains.items():
        base = cfg['base']
        methods = {
            'rgb_greedy': {'correct': 0, 'total': 0, 'exact_cubes': 0, 'ro_err': 0, 'ro_tot': 0},
            'lab_greedy': {'correct': 0, 'total': 0, 'exact_cubes': 0, 'ro_err': 0, 'ro_tot': 0},
            'hungarian_6x9': {'correct': 0, 'total': 0, 'exact_cubes': 0, 'ro_err': 0, 'ro_tot': 0},
        }

        for _ in range(n_cubes):
            true_state, _ = generate_scramble(20)
            raw_by_face = {}
            for fi, f in enumerate(FACE_ORDER):
                face_bgrs = []
                for ci in range(9):
                    tc = true_state[fi * 9 + ci]
                    col = np.array(base[tc], dtype=np.float64)
                    if ci != 4:
                        col += np_rng.normal(0, cfg['noise_std'], size=3)
                        # Simulate specular glare / slight red-orange shift
                        if rng.random() < cfg['glare_prob']:
                            glare = rng.uniform(14, 34)
                            col = col * 0.88 + np.array([glare, glare * 1.1, glare * 1.05])
                    else:
                        col += np_rng.normal(0, 3.0, size=3)
                    col = np.clip(col, 0, 255)
                    face_bgrs.append((float(col[0]), float(col[1]), float(col[2])))
                raw_by_face[f] = face_bgrs

            centers_bgr = {f: np.array(raw_by_face[f][4]) for f in FACE_ORDER}
            centers_lab = {f: bgr2lab(raw_by_face[f][4]) for f in FACE_ORDER}

            # Method A: Greedy RGB
            rgb_pred = []
            # Method B: Greedy CIE Lab (CIEDE2000)
            lab_pred = []
            for fi, f in enumerate(FACE_ORDER):
                for ci in range(9):
                    if ci == 4:
                        rgb_pred.append(f)
                        lab_pred.append(f)
                        continue
                    bgr = raw_by_face[f][ci]
                    rgb_f = min(FACE_ORDER, key=lambda k: float(np.linalg.norm(np.array(bgr) - centers_bgr[k])))
                    lab_s = bgr2lab(bgr)
                    lab_f = min(FACE_ORDER, key=lambda k: ciede2000(lab_s, centers_lab[k]))
                    rgb_pred.append(rgb_f)
                    lab_pred.append(lab_f)

            rgb_state = ''.join(rgb_pred)
            lab_state = ''.join(lab_pred)

            # Method C: White-Patch + 6x9 Hungarian Global Assignment
            hung_res = solve_global_colors(raw_by_face, use_white_balance=True)
            hung_state = hung_res['state']

            for mname, pred_state in [
                ('rgb_greedy', rgb_state),
                ('lab_greedy', lab_state),
                ('hungarian_6x9', hung_state),
            ]:
                m = methods[mname]
                if pred_state == true_state:
                    m['exact_cubes'] += 1
                for idx in range(54):
                    if idx % 9 == 4:
                        continue
                    t_ch, p_ch = true_state[idx], pred_state[idx]
                    m['total'] += 1
                    if t_ch == p_ch:
                        m['correct'] += 1
                    if t_ch in ('R', 'L'):
                        m['ro_tot'] += 1
                        if p_ch != t_ch:
                            m['ro_err'] += 1

        results[dname] = {
            mname: {
                'sticker_acc_pct': round(100.0 * m['correct'] / m['total'], 2),
                'cube_exact_pct': round(100.0 * m['exact_cubes'] / n_cubes, 2),
                'ro_err_pct': round(100.0 * m['ro_err'] / max(1, m['ro_tot']), 2),
            }
            for mname, m in methods.items()
        }

    return results


def run_exp3_geometry_benchmarks(n_orient=100, n_pnp=150):
    """Benchmark 4^6 Orientation CSP and solvePnP 6DoF Pose Accuracy."""
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)

    # A) 4^6 Orientation Alignment
    exact = 0
    unique = 0
    nodes = []
    t0 = time.perf_counter()
    for _ in range(n_orient):
        true_state, _ = generate_scramble(20)
        mis = ''.join(
            ''.join(rotate_grid_3x3(list(true_state[i * 9:i * 9 + 9]), rng.randint(0, 3)))
            for i in range(6)
        )
        r = solve_face_orientations(mis)
        if r['ok']:
            nodes.append(r['checked_nodes'])
            if r['num_valid_candidates'] == 1:
                unique += 1
            if r['state'] == true_state:
                exact += 1
    orient_ms = ((time.perf_counter() - t0) * 1000.0) / n_orient

    # B) solvePnP (IPPE_SQUARE) 6DoF accuracy under realistic sigma=2.0px corner noise
    K, dist, _ = load_camera_intrinsics(640, 480)
    rot_errs_deg = []
    trans_errs_mm = []
    reproj_errs_px = []

    for _ in range(n_pnp):
        ang = np.radians([rng.uniform(-32, 32), rng.uniform(-32, 32), rng.uniform(-30, 30)])
        rx = np.array([[1, 0, 0], [0, math.cos(ang[0]), -math.sin(ang[0])], [0, math.sin(ang[0]), math.cos(ang[0])]])
        ry = np.array([[math.cos(ang[1]), 0, math.sin(ang[1])], [0, 1, 0], [-math.sin(ang[1]), 0, math.cos(ang[1])]])
        rz = np.array([[math.cos(ang[2]), -math.sin(ang[2]), 0], [math.sin(ang[2]), math.cos(ang[2]), 0], [0, 0, 1]])
        R_gt = rz @ ry @ rx
        rvec_gt, _ = cv2.Rodrigues(R_gt)
        tvec_gt = np.array([[rng.uniform(-70, 70)], [rng.uniform(-55, 55)], [rng.uniform(220, 460)]], dtype=np.float64)

        pts2d, _ = cv2.projectPoints(FRONT_FACE_3D, rvec_gt, tvec_gt, K, dist)
        noisy_2d = pts2d.reshape(4, 2) + np_rng.normal(0, 2.0, size=(4, 2))
        pose = estimate_cube_pose(noisy_2d, K, dist)
        if not pose['ok']:
            continue

        R_est = pose['R']
        t_est = pose['tvec']
        trace_val = float(np.clip((np.trace(R_gt.T @ R_est) - 1.0) / 2.0, -1.0, 1.0))
        rot_err = math.degrees(math.acos(trace_val))
        trans_err = float(np.linalg.norm(t_est - tvec_gt))
        rot_errs_deg.append(rot_err)
        trans_errs_mm.append(trans_err)
        reproj_errs_px.append(pose['reproj_err_px'])

    return {
        'orientation_csp': {
            'tested': n_orient,
            'exact_recovery_pct': round(100.0 * exact / n_orient, 2),
            'unique_solution_pct': round(100.0 * unique / n_orient, 2),
            'avg_nodes': round(float(np.mean(nodes)), 1),
            'pruning_speedup_x': round(4096.0 / max(1.0, float(np.mean(nodes))), 1),
            'avg_time_ms': round(orient_ms, 2),
        },
        'pnp_6dof': {
            'tested': n_pnp,
            'noise_sigma_px': 2.0,
            'mean_rot_err_deg': round(float(np.mean(rot_errs_deg)), 2),
            'median_rot_err_deg': round(float(np.median(rot_errs_deg)), 2),
            'mean_trans_err_mm': round(float(np.mean(trans_errs_mm)), 2),
            'mean_reproj_err_px': round(float(np.mean(reproj_errs_px)), 2),
        },
    }


def render_ar_showcase(weights_path, out_path):
    """Render a 2x2 showcase of 3D AR move arrows (R, U', F, D2) on real GAN cube photo."""
    real_path = '/home/svania/.gemini/antigravity/brain/2e9540e0-343b-4252-835f-d3bc6f8f090e/.user_uploaded/media_1798260016287_2ca4ec0b.jpg'
    if not os.path.exists(real_path):
        return False
    im = cv2.imread(real_path)
    h, w = im.shape[:2]
    frame = cv2.resize(im[int(h * 0.17):int(h * 0.83), int(w * 0.06):int(w * 0.80)], (640, 480))

    yolo = YOLO(weights_path)
    device = 0 if torch.cuda.is_available() else 'cpu'
    res = yolo.predict(frame, imgsz=640, conf=0.35, device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return False
    best_i = int(res.boxes.conf.argmax().item())
    kps = res.keypoints.xy[best_i].cpu().numpy()[:4].astype(np.float32)

    K, dist, _ = load_camera_intrinsics(640, 480)
    pose = estimate_cube_pose(kps, K, dist)

    tiles = []
    for idx, mv in enumerate(['R', "U'", 'F', 'D2']):
        vis = frame.copy()
        cv2.polylines(vis, [kps.astype(np.int32).reshape((-1, 1, 2))], True, (80, 240, 110), 2, cv2.LINE_AA)
        vis = draw_ar_overlay(vis, pose, mv, idx, 20, K, dist)
        tiles.append(cv2.resize(vis, (480, 360)))

    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    cv2.imwrite(out_path, grid)
    return True


def plot_charts(exp1, exp2, exp3, out_png):
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    fig.patch.set_facecolor('#0b101b')
    for ax in axes:
        ax.set_facecolor('#131b2c')
        ax.grid(axis='y', linestyle='--', alpha=0.22)

    # Panel 1: Detection Ablation (OpenCV vs YOLOv8n-pose)
    ax = axes[0]
    labels = ['Recall (%) ↑', 'Corner Err (px) ↓', 'FP Rate (%) ↓']
    ocv_vals = [exp1['opencv']['recall_pct'], exp1['opencv']['mean_corner_err_px'], exp1['opencv']['fp_rate_pct']]
    yolo_vals = [exp1['yolo']['recall_pct'], exp1['yolo']['mean_corner_err_px'], exp1['yolo']['fp_rate_pct']]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, ocv_vals, w, label=f"OpenCV Canny ({exp1['opencv']['fps']:.0f} FPS)", color='#64748b')
    b2 = ax.bar(x + w / 2, yolo_vals, w, label=f"YOLOv8n-pose ({exp1['yolo']['fps']:.0f} FPS)", color='#10b981')
    ax.set_title('1. Cube Localization: OpenCV vs YOLOv8n-pose', fontsize=11, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 120)
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    for bar in list(b1) + list(b2):
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f'{v:.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # Panel 2: Color Classification Ablation (Whole-Cube 54/54 Exact Match %)
    ax = axes[1]
    domains = list(exp2.keys())
    x = np.arange(len(domains))
    w = 0.25
    rgb_v = [exp2[d]['rgb_greedy']['cube_exact_pct'] for d in domains]
    lab_v = [exp2[d]['lab_greedy']['cube_exact_pct'] for d in domains]
    hun_v = [exp2[d]['hungarian_6x9']['cube_exact_pct'] for d in domains]
    b1 = ax.bar(x - w, rgb_v, w, label='Greedy RGB', color='#f97316')
    b2 = ax.bar(x,     lab_v, w, label='Greedy CIE Lab', color='#3b82f6')
    b3 = ax.bar(x + w, hun_v, w, label='WB + 6×9 Hungarian', color='#10b981')
    ax.set_title('2. Color Ablation: Whole-Cube 54/54 Exact Rate (%)', fontsize=11, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=9)
    ax.set_ylim(0, 118)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    for bar in list(b1) + list(b2) + list(b3):
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f'{v:.0f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Panel 3: Red/Orange Confusion Rate (%) across lighting
    ax = axes[2]
    ro_rgb = [exp2[d]['rgb_greedy']['ro_err_pct'] for d in domains]
    ro_lab = [exp2[d]['lab_greedy']['ro_err_pct'] for d in domains]
    ro_hun = [exp2[d]['hungarian_6x9']['ro_err_pct'] for d in domains]
    b1 = ax.bar(x - w, ro_rgb, w, label='Greedy RGB', color='#ef4444')
    b2 = ax.bar(x,     ro_lab, w, label='Greedy CIE Lab', color='#f59e0b')
    b3 = ax.bar(x + w, ro_hun, w, label='WB + 6×9 Hungarian', color='#06b6d4')
    ax.set_title('3. Red / Orange Confusion Error Rate (%) ↓', fontsize=11, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=9)
    ax.set_ylim(0, max(ro_rgb + ro_lab + ro_hun + [5.0]) * 1.28)
    ax.legend(frameon=False, fontsize=8.5)
    for bar in list(b1) + list(b2) + list(b3):
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f'{v:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout(pad=2.0)
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    reports_dir = os.path.join(ROOT_DIR, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    weights = os.path.join(ROOT_DIR, 'models', 'cube_pose_best.pt')
    val_dir = os.path.join(ROOT_DIR, 'datasets', 'cube_pose')

    print('Running Exp 1: OpenCV vs YOLOv8n-pose detection ablation...')
    exp1 = run_exp1_detection_ablation(val_dir, weights)
    print(json.dumps(exp1, indent=2))

    print('Running Exp 2: RGB vs CIE Lab vs White-Patch + 6x9 Hungarian color ablation...')
    exp2 = run_exp2_color_ablation(n_cubes=80)
    print(json.dumps(exp2, indent=2))

    print('Running Exp 3: 4^6 Orientation CSP & solvePnP 6DoF pose benchmarks...')
    exp3 = run_exp3_geometry_benchmarks(n_orient=100, n_pnp=150)
    print(json.dumps(exp3, indent=2))

    ar_png = os.path.join(reports_dir, 'ar_3d_preview.jpg')
    render_ar_showcase(weights, ar_png)

    chart_png = os.path.join(reports_dir, 'cv_ablation_charts.png')
    plot_charts(exp1, exp2, exp3, chart_png)

    all_res = {'exp1_detection': exp1, 'exp2_color': exp2, 'exp3_geometry': exp3}
    with open(os.path.join(reports_dir, 'ablation_results.json'), 'w') as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)

    # Write clean Markdown table summary for CV course report
    md = [
        '# Cube 3D — CV Ablation & Quantitative Benchmark Summary\n',
        '## 1. Cube Detection & 4-Corner Localization (300 Val Images: 269 Pos + 31 Hard Neg)\n',
        '| Detector | Recall (%) | FP Rate (%) | Mean Corner Err (px) | Latency (ms) | FPS |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
        f"| OpenCV Canny + 3×3 Contours | {exp1['opencv']['recall_pct']}% | {exp1['opencv']['fp_rate_pct']}% | {exp1['opencv']['mean_corner_err_px']} | {exp1['opencv']['latency_ms']} | {exp1['opencv']['fps']} |",
        f"| **YOLOv8n-pose (RTX 4060)** | **{exp1['yolo']['recall_pct']}%** | **{exp1['yolo']['fp_rate_pct']}%** | **{exp1['yolo']['mean_corner_err_px']}** | **{exp1['yolo']['latency_ms']}** | **{exp1['yolo']['fps']}** |\n",
        '## 2. Color Classification Ablation (80 Scrambled Cubes × 3 Lighting Domains)\n',
        '| Lighting Domain | Method | Sticker Acc (%) | Whole-Cube 54/54 Exact (%) | Red/Orange Error (%) |',
        '| :--- | :--- | :---: | :---: | :---: |',
    ]
    for dname, mdict in exp2.items():
        for mlabel, mkey in [('Greedy RGB', 'rgb_greedy'), ('Greedy CIE Lab (CIEDE2000)', 'lab_greedy'), ('**WB + 6×9 Hungarian**', 'hungarian_6x9')]:
            v = mdict[mkey]
            md.append(f"| {dname} | {mlabel} | {v['sticker_acc_pct']}% | {v['cube_exact_pct']}% | {v['ro_err_pct']}% |")

    oc = exp3['orientation_csp']
    pn = exp3['pnp_6dof']
    md.extend([
        '\n## 3. 3D Geometry Benchmarks\n',
        f"- **$4^6$ Orientation Alignment CSP + Group Theory** ({oc['tested']} randomly rotated scrambled cubes): Exact Recovery = **{oc['exact_recovery_pct']}%**, Unique Solution = **{oc['unique_solution_pct']}%**, Avg Visited Nodes = **{oc['avg_nodes']} / 4096** (**{oc['pruning_speedup_x']}×** pruning speedup), Avg Time = **{oc['avg_time_ms']} ms**.",
        f"- **6DoF `solvePnP` (IPPE_SQUARE)** ({pn['tested']} 3D poses, corner noise $\\sigma = {pn['noise_sigma_px']}$ px): Mean Rotation Error = **{pn['mean_rot_err_deg']}°** (median **{pn['median_rot_err_deg']}°**), Mean Translation Error = **{pn['mean_trans_err_mm']} mm**, Mean Reprojection Error = **{pn['mean_reproj_err_px']} px**.\n",
    ])

    with open(os.path.join(reports_dir, 'ablation_summary.md'), 'w') as f:
        f.write('\n'.join(md))

    print(f'Saved charts & reports to {reports_dir}/')


if __name__ == '__main__':
    main()
