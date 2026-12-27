#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Head-to-Head Simulation & Zero-Shot Real-Image Comparison:
  Original CIE Lab / Hungarian / Joint MAP Pipeline
    vs.
  Pretrained ConvNeXt-Tiny + Multi-Scale 3x3 RoIAlign 9x6 Dual-Head (+ Neural Joint MAP)

Evaluates on IDENTICAL rendered 240x240 warped cube faces across 5 lighting domains
(with random 0/90/180/270-deg per-face hand rotations for Joint MAP solvers),
plus Hard-Negative rejection (synthetic + real user webcam screenshot),
Zero-Shot held-out real cube images, and GPU latency.
"""

import json
import os
import random
import sys
import time
import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
SCRIPTS_DIR = os.path.join(ROOT_DIR, 'scripts')
for p in (SRC_DIR, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from color_solver import solve_global_colors
from cube_model import FACE_ORDER, generate_scramble
from cube_topology import rotate_grid_3x3
from cv_engine import CameraScanner, DST_QUAD, WARP_SIZE
from joint_cube_solver import solve_cube_joint_map
from neural_color_net import (
    DEFAULT_ROI_WEIGHTS,
    FACE_TO_IDX,
    NeuralColorClassifier,
    solve_neural_joint_map,
)
from train_neural_color_net import (
    render_hard_negative_patch,
    render_synthetic_warped_face,
)
from triface_engine import rotate_texture_cw90

DOMAINS = [
    ('neutral',       'Neutral Indoor'),
    ('warm_tungsten', 'Warm Tungsten (2700K)'),
    ('cool_glare',    'Cool + Specular Glare'),
    ('dim_shadow',    'Dim Shadow + ISO Noise'),
    ('mixed',         'Cross-Face Mixed + Jitter'),
]


def count_red_orange_errors(gt_state, pred_state):
    ro_total = 0
    ro_err = 0
    for idx, (g, p) in enumerate(zip(gt_state, pred_state)):
        if idx % 9 == 4:
            continue
        if g in ('R', 'L'):
            ro_total += 1
            if p != g:
                ro_err += 1
    return ro_err, ro_total


def run_benchmark(cubes_per_domain=50):
    scanner = CameraScanner()
    clf = NeuralColorClassifier(DEFAULT_ROI_WEIGHTS)
    print(f'Benchmarking on device={clf.device} ({cubes_per_domain} full cubes × {len(DOMAINS)} domains)...')

    # Warmup GPU
    dummy = np.zeros((240, 240, 3), dtype=np.uint8)
    for _ in range(5):
        clf.predict_one(dummy)

    # Measure single-face & 6-face batch latency
    t0 = time.perf_counter()
    for _ in range(100):
        clf.predict_one(dummy)
    lat_1_ms = (time.perf_counter() - t0) * 10.0

    t0 = time.perf_counter()
    for _ in range(50):
        clf.predict_batch([dummy] * 6)
    lat_6_ms = (time.perf_counter() - t0) * 20.0
    print(f'Latency: single-face = {lat_1_ms:.2f} ms ({1000.0/lat_1_ms:.1f} FPS) | 6-face batch = {lat_6_ms:.2f} ms')

    methods = [
        'lab_greedy',
        'lab_hungarian',
        'lab_joint_map',
        'neural_direct',
        'neural_joint_map',
    ]
    domain_results = {}

    for d_idx, (d_key, d_name) in enumerate(DOMAINS):
        rng = random.Random(50000 + d_idx * 1000)
        np_rng = np.random.default_rng(50000 + d_idx * 1000)
        stats = {
            m: {'cells_ok': 0, 'cells_tot': 0, 'cubes_exact': 0, 'ro_err': 0, 'ro_tot': 0}
            for m in methods
        }
        valid_pos_ok = 0
        valid_pos_tot = 0

        for ci in range(cubes_per_domain):
            gt_state, _ = generate_scramble(20)
            palette_idx = rng.randrange(5)

            warped_canon = {}
            warped_rot = {}
            raw_bgr_canon = {}
            raw_bgr_rot = {}
            face_rots = {}

            for fi, f in enumerate(FACE_ORDER):
                gt_face = [FACE_TO_IDX[ch] for ch in gt_state[fi * 9:fi * 9 + 9]]
                jitter = 9.0 if d_key == 'mixed' else 6.0
                w_img, _ = render_synthetic_warped_face(
                    rng,
                    np_rng,
                    labels_9=gt_face,
                    lighting_mode=d_key,
                    jitter_px=jitter,
                    allow_finger=(d_key != 'neutral'),
                    palette_idx=palette_idx,
                )
                # Random 90-deg in-plane hand rotation to test Joint MAP 4^6 orientation recovery
                rot_k = rng.randrange(4)
                w_rot = rotate_texture_cw90(w_img, rot_k)

                warped_canon[f] = w_img
                warped_rot[f] = w_rot
                face_rots[f] = rot_k

                # Exact production BGR extraction
                raw_bgr_canon[f] = [scanner._extract_warped_cell_bgr(w_img, i, False) for i in range(9)]
                raw_bgr_rot[f] = [scanner._extract_warped_cell_bgr(w_rot, i, False) for i in range(9)]

            # --- Baselines 1 & 2: Greedy CIE Lab + White-Patch 6x9 Hungarian (on canonical faces) ---
            res_col = solve_global_colors(raw_bgr_canon, use_white_balance=True)
            pred_greedy = res_col['greedy_state']
            pred_hung = res_col['state']

            # --- Baseline 3: Existing Lab Joint MAP (on randomly rotated 6 faces!) ---
            res_lab_jm = solve_cube_joint_map(raw_bgr_rot, time_budget_s=0.35)
            pred_lab_jm = res_lab_jm['state']

            # --- New Method 1: ConvNeXt-Tiny 3x3 RoI Direct Argmax (on canonical faces) ---
            out_canon = clf.predict_batch([warped_canon[f] for f in FACE_ORDER])
            pred_neural_dir = ''.join(''.join(o['faces_9']) for o in out_canon)
            for o in out_canon:
                valid_pos_tot += 1
                if o['valid_prob'] >= 0.5:
                    valid_pos_ok += 1

            # --- New Method 2: ConvNeXt-Tiny 3x3 RoI + Neural Joint MAP (on randomly rotated 6 faces!) ---
            out_rot = clf.predict_batch([warped_rot[f] for f in FACE_ORDER])
            lp_by_face = {f: out_rot[fi]['log_probs_9x6'] for fi, f in enumerate(FACE_ORDER)}
            res_n_jm = solve_neural_joint_map(lp_by_face, time_budget_s=0.35)
            pred_neural_jm = res_n_jm['state']

            preds_map = {
                'lab_greedy': pred_greedy,
                'lab_hungarian': pred_hung,
                'lab_joint_map': pred_lab_jm,
                'neural_direct': pred_neural_dir,
                'neural_joint_map': pred_neural_jm,
            }

            for m_key, p_state in preds_map.items():
                st = stats[m_key]
                ok_c = sum(1 for i in range(54) if i % 9 != 4 and p_state[i] == gt_state[i])
                st['cells_ok'] += ok_c
                st['cells_tot'] += 48
                if p_state == gt_state:
                    st['cubes_exact'] += 1
                re, rt = count_red_orange_errors(gt_state, p_state)
                st['ro_err'] += re
                st['ro_tot'] += rt

        domain_results[d_key] = {
            'name': d_name,
            'pos_valid_recall': round(100.0 * valid_pos_ok / max(1, valid_pos_tot), 2),
            'metrics': {
                m: {
                    'sticker_acc': round(100.0 * stats[m]['cells_ok'] / max(1, stats[m]['cells_tot']), 2),
                    'cube_exact': round(100.0 * stats[m]['cubes_exact'] / max(1, cubes_per_domain), 1),
                    'ro_err': round(100.0 * stats[m]['ro_err'] / max(1, stats[m]['ro_tot']), 2),
                }
                for m in methods
            },
        }
        print(
            f"[{d_name:26s}] Cube 54/54 Exact: "
            f"LabGreedy={domain_results[d_key]['metrics']['lab_greedy']['cube_exact']:5.1f}% | "
            f"LabHung={domain_results[d_key]['metrics']['lab_hungarian']['cube_exact']:5.1f}% | "
            f"LabJointMAP={domain_results[d_key]['metrics']['lab_joint_map']['cube_exact']:5.1f}% | "
            f"RoIDirect={domain_results[d_key]['metrics']['neural_direct']['cube_exact']:5.1f}% | "
            f"RoI+JointMAP={domain_results[d_key]['metrics']['neural_joint_map']['cube_exact']:5.1f}%"
        )

    # --- Hard-Negative Rejection Test (200 synthetic + real user webcam screenshot 590 crops) ---
    rng_neg = random.Random(77777)
    np_rng_neg = np.random.default_rng(77777)
    syn_negs = [render_hard_negative_patch(rng_neg, np_rng_neg) for _ in range(200)]
    syn_neg_out = clf.predict_batch(syn_negs)
    syn_neg_fp = sum(1 for o in syn_neg_out if o['valid_prob'] >= 0.5)

    real_cam_fp = None
    real_cam_tot = 0
    shot_path = '/home/svania/.gemini/antigravity/brain/96013e91-ff62-4108-ba29-db81e179e1c3/.user_uploaded/media_1798294291485_95b1d8bb.jpg'
    if os.path.exists(shot_path):
        shot = cv2.imread(shot_path)
        sh, sw = shot.shape[:2]
        cam_crop = cv2.resize(shot[int(sh * 0.135):int(sh * 0.40), int(sw * 0.125):int(sw * 0.305)], (640, 480))
        crops = []
        for sz in (120, 160, 200, 260):
            for y in range(0, 480 - sz + 1, 32):
                for x in range(0, 640 - sz + 1, 32):
                    crops.append(cv2.resize(cam_crop[y:y + sz, x:x + sz], (240, 240)))
        real_cam_tot = len(crops)
        real_cam_fp = 0
        for i in range(0, len(crops), 64):
            outs = clf.predict_batch(crops[i:i + 64])
            real_cam_fp += sum(1 for o in outs if o['valid_prob'] >= 0.5)
    print(f"\n[HARD NEGATIVES] Synthetic FP: {syn_neg_fp}/200 ({100*syn_neg_fp/200:.2f}%) | Real Webcam Crops FP: {real_cam_fp}/{real_cam_tot}")

    # --- Zero-Shot Held-Out Real Cube Faces ---
    print("\n=== ZERO-SHOT HELD-OUT REAL CUBE FACES ===")
    real_eval = []
    real_specs = [
        ('real_gan_white_warped.jpg', os.path.join(ROOT_DIR, 'runs/cube_pose/real_eval/real_gan_white_warped.jpg'), 'UUUUUUUUU', False),
        ('demo-calibrate-mode.jpg (Orange)', os.path.join(ROOT_DIR, 'demo-calibrate-mode.jpg'), 'LLLLLLLLL', True),
        ('demo-calibrate-mode-success.jpg (Yellow)', os.path.join(ROOT_DIR, 'demo-calibrate-mode-success.jpg'), 'DDDDDDDDD', True),
    ]
    for label, path, gt9, need_yolo in real_specs:
        if not os.path.exists(path):
            continue
        im = cv2.imread(path)
        if need_yolo:
            w, _, _ = scanner._detect_with_yolo(im, conf_thresh=0.35)
            if w is None:
                continue
        else:
            w = im
        o = clf.predict_one(w)
        pred9 = ''.join(o['faces_9'])
        hits = sum(1 for a, b in zip(pred9, gt9) if a == b)
        real_eval.append({'name': label, 'gt': gt9, 'pred': pred9, 'hits': hits, 'valid_prob': round(o['valid_prob'], 4)})
        print(f"  {label:42s} | valid={o['valid_prob']:.4f} | pred={pred9} (gt={gt9}, {hits}/9)")

    # Write markdown report
    report_path = os.path.join(ROOT_DIR, 'reports', 'neural_roi_ablation.md')
    lines = [
        '# ConvNeXt-Tiny 3×3 RoIAlign Dual-Head vs Original CIE Lab Pipeline — Simulation Comparison\n',
        f'- **Model**: `ConvNeXt-Tiny` (Stage3 14×14 + Stage4 7×7 + Global Context + 3×3 Inset `RoIAlign`) — `{lat_1_ms:.2f} ms/face` ({1000.0/lat_1_ms:.0f} FPS), `{lat_6_ms:.2f} ms / 6-face batch`\n',
        f'- **Test Scale**: `{cubes_per_domain}` scrambled 54-sticker cubes per domain (`{cubes_per_domain * len(DOMAINS)}` cubes = `{cubes_per_domain * len(DOMAINS) * 6}` faces)\n\n',
        '## 1. Whole-Cube 54/54 Exact Match (%) & Red/Orange Error (%)\n',
        '| Lighting Domain | Lab Greedy | Lab + 6×9 Hungarian | Lab Joint MAP (4⁶+ECC) | **RoI-Net Direct** | **RoI-Net + Joint MAP (4⁶+ECC)** |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ]
    for d_key, d_name in DOMAINS:
        m = domain_results[d_key]['metrics']
        lines.append(
            f"| {d_name} | {m['lab_greedy']['cube_exact']:.1f}% ({m['lab_greedy']['ro_err']:.1f}% R/O) | "
            f"{m['lab_hungarian']['cube_exact']:.1f}% ({m['lab_hungarian']['ro_err']:.1f}% R/O) | "
            f"{m['lab_joint_map']['cube_exact']:.1f}% ({m['lab_joint_map']['ro_err']:.1f}% R/O) | "
            f"**{m['neural_direct']['cube_exact']:.1f}%** ({m['neural_direct']['ro_err']:.1f}% R/O) | "
            f"**{m['neural_joint_map']['cube_exact']:.1f}%** ({m['neural_joint_map']['ro_err']:.1f}% R/O) |"
        )
    lines.append('\n## 2. Hard-Negative Rejection & Zero-Shot Real Cube Faces\n')
    lines.append(f'- Synthetic Hard Negatives (faces/glasses/clutter) FP: **{syn_neg_fp}/200 ({100*syn_neg_fp/200:.2f}%)**')
    if real_cam_fp is not None:
        lines.append(f'- Real User Webcam Non-Cube Sliding Crops FP: **{real_cam_fp}/{real_cam_tot} ({100*real_cam_fp/max(1,real_cam_tot):.2f}%)**')
    for r in real_eval:
        lines.append(f"- Zero-Shot `{r['name']}`: **{r['hits']}/9** (`pred={r['pred']}`, `valid_prob={r['valid_prob']}`)")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nSaved report to {report_path}')


if __name__ == '__main__':
    run_benchmark(cubes_per_domain=50)
