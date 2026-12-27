#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Quantitative Verification Benchmark for the 3-Pillar CV Flagship Bundle:
  Pillar 1: Sub-pixel 16-pt Internal Grid Refinement + Velocity-Adaptive SE(3) Lie-Group Filter
  Pillar 2: Multi-Frame Fast IALM-RPCA Specular Separation + Multi-View Photometric Gain Compensation
  Pillar 3: Group-Theory Self-Supervised Test-Time Adaptation (TTA) on OOD Unseen Cube Palette
  + Full End-to-End Integration Verification (CameraScanner + web_server + real images)
"""

import json
import math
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

from ar_guide import CUBE_HALF_MM, estimate_cube_pose, load_camera_intrinsics
from cube_model import FACE_ORDER, generate_scramble, validate_and_solve
from cv_engine import CameraScanner, DST_QUAD, WARP_SIZE
from generate_yolo_dataset import _draw_rounded_rect, _rot_matrix
from geometry_refiner import (
    GRID_16_3D_MM,
    SE3PoseFilter,
    estimate_cube_pose_16pt,
    refine_cube_grid_16pt,
)
from helpers import bgr2lab, ciede2000
from neural_color_net import (
    DEFAULT_ROI_WEIGHTS,
    FACE_TO_IDX,
    NeuralColorClassifier,
    solve_neural_joint_map,
)
from photometric_fusion import (
    compensate_multiview_gain,
    render_rpca_triplet,
    rpca_specular_separation,
)
from train_neural_color_net import CUBE_PALETTES_BGR, render_synthetic_warped_face
from triface_engine import rotate_texture_cw90


def _rot_err_deg(R_pred, R_gt):
    dR = R_pred.T @ R_gt
    tr = float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def benchmark_pillar1_geometry(n_poses=80):
    """Test 16-pt sub-pixel grid refinement vs noisy 4-pt YOLO PnP + SE(3) jitter suppression."""
    K, dist, _ = load_camera_intrinsics(640, 480)
    rng = random.Random(101)
    np_rng = np.random.default_rng(101)

    # Render clean high-res face texture
    palette = CUBE_PALETTES_BGR[0]
    tex = np.full((240, 240, 3), 22, dtype=np.uint8)
    for idx in range(9):
        r, c = divmod(idx, 3)
        _draw_rounded_rect(tex, c * 80 + 7, r * 80 + 7, (c + 1) * 80 - 7, (r + 1) * 80 - 7, 9, palette[idx % 6])

    front_3d = np.array([
        [-CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
        [ CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
        [ CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
        [-CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
    ], dtype=np.float64)

    corner_err_4, corner_err_16 = [], []
    rot_err_4, rot_err_16 = [], []
    trans_err_4, trans_err_16 = [], []
    lat_16_ms = []
    refined_ok = 0

    for _ in range(n_poses):
        R_gt = _rot_matrix(rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-25, 25))
        t_gt = np.array([[rng.uniform(-45, 45)], [rng.uniform(-35, 35)], [rng.uniform(220, 380)]], dtype=np.float64)
        rvec_gt, _ = cv2.Rodrigues(R_gt)
        proj4, _ = cv2.projectPoints(front_3d, rvec_gt, t_gt, K, dist)
        gt_quad = proj4.reshape(4, 2).astype(np.float32)

        # Render 640x480 image with cube projected at exact GT pose
        frame = np.full((480, 640, 3), 140, dtype=np.uint8)
        H_proj = cv2.getPerspectiveTransform(DST_QUAD, gt_quad)
        warped_in = cv2.warpPerspective(tex, H_proj, (640, 480))
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(gt_quad).astype(np.int32), 255)
        frame = np.where(mask[:, :, None] > 0, warped_in, frame)

        # Add realistic YOLO corner localization noise (sigma = 3.5 px)
        noisy_quad = gt_quad + np_rng.normal(0.0, 3.5, size=(4, 2)).astype(np.float32)

        p4 = estimate_cube_pose(noisy_quad, K, dist)
        t0 = time.perf_counter()
        g16 = refine_cube_grid_16pt(frame, noisy_quad)
        p16 = estimate_cube_pose_16pt(g16['pts16_img'], K, dist) if g16['ok'] else p4
        lat_16_ms.append((time.perf_counter() - t0) * 1000.0)

        if g16['ok']:
            refined_ok += 1
            corner_err_4.append(float(np.mean(np.linalg.norm(noisy_quad - gt_quad, axis=1))))
            corner_err_16.append(float(np.mean(np.linalg.norm(g16['refined_quad'] - gt_quad, axis=1))))
            rot_err_4.append(_rot_err_deg(p4['R'], R_gt))
            rot_err_16.append(_rot_err_deg(p16['R'], R_gt))
            trans_err_4.append(float(np.linalg.norm(p4['tvec'] - t_gt)))
            trans_err_16.append(float(np.linalg.norm(p16['tvec'] - t_gt)))

    # Test Temporal IPPE Disambiguation + SE(3) Lie-Group Filter jitter reduction (60 frames, 30 FPS)
    se3 = SE3PoseFilter()
    R_hold = _rot_matrix(10.0, -14.0, 5.0)
    t_hold = np.array([[10.0], [-5.0], [280.0]], dtype=np.float64)
    rvec_h, _ = cv2.Rodrigues(R_hold)
    gt_16_hold = cv2.projectPoints(GRID_16_3D_MM, rvec_h, t_hold, K, dist)[0].reshape(16, 2).astype(np.float32)

    raw_eulers, filt_eulers = [], []
    for f_idx in range(60):
        n16 = gt_16_hold + np_rng.normal(0.0, 1.8, size=(16, 2)).astype(np.float32)
        p_raw = estimate_cube_pose(n16[[0, 3, 15, 12]], K, dist)
        p_16_t = estimate_cube_pose_16pt(n16, K, dist, prev_R=se3._R)
        p_flt = se3.update(p_16_t, timestamp=f_idx / 30.0)
        if f_idx >= 10:
            raw_eulers.append(p_raw['euler_deg'])
            filt_eulers.append(p_flt['euler_deg'])
    raw_jitter = float(np.mean(np.std(np.array(raw_eulers), axis=0)))
    filt_jitter = float(np.mean(np.std(np.array(filt_eulers), axis=0)))

    return {
        'refined_lock_rate': round(100.0 * refined_ok / n_poses, 1),
        'corner_err_4pt_px': round(float(np.mean(corner_err_4)), 2),
        'corner_err_16pt_px': round(float(np.mean(corner_err_16)), 2),
        'rot_err_4pt_deg': round(float(np.mean(rot_err_4)), 2),
        'rot_err_16pt_deg': round(float(np.mean(rot_err_16)), 2),
        'trans_err_4pt_mm': round(float(np.mean(trans_err_4)), 2),
        'trans_err_16pt_mm': round(float(np.mean(trans_err_16)), 2),
        'se3_raw_jitter_deg': round(raw_jitter, 2),
        'se3_filt_jitter_deg': round(filt_jitter, 2),
        'jitter_reduction_x': round(raw_jitter / max(1e-3, filt_jitter), 2),
        'latency_ms': round(float(np.mean(lat_16_ms)), 2),
    }


def benchmark_pillar2_photometric(n_seqs=40, n_cubes_gain=30):
    """Test Fast IALM-RPCA specular separation PSNR & dE + Multi-View Gain Compensation."""
    rng = random.Random(202)
    np_rng = np.random.default_rng(202)

    psnr_raw, psnr_med, psnr_rpca = [], [], []
    de_raw, de_med, de_rpca = [], [], []
    rpca_ms = []
    saved_sample_triplet = None

    for seq_i in range(n_seqs):
        # Ground-truth clean diffuse face (zero glare, zero noise)
        palette = CUBE_PALETTES_BGR[seq_i % len(CUBE_PALETTES_BGR)]
        clean = np.full((240, 240, 3), 24, dtype=np.uint8)
        for idx in range(9):
            r, c = divmod(idx, 3)
            _draw_rounded_rect(clean, c * 80 + 7, r * 80 + 7, (c + 1) * 80 - 7, (r + 1) * 80 - 7, 9, palette[rng.randrange(6)])

        # Simulate 7 handheld frames with moving strong specular glare spot + ISO noise
        frames = []
        gx0, gy0 = rng.randint(45, 195), rng.randint(45, 195)
        vx, vy = rng.uniform(-22, 22), rng.uniform(-22, 22)
        for k in range(7):
            im = clean.astype(np.float32)
            gx = int(np.clip(gx0 + (k - 3) * vx, 20, 220))
            gy = int(np.clip(gy0 + (k - 3) * vy, 20, 220))
            gr = rng.randint(34, 56)
            yy, xx = np.ogrid[:240, :240]
            gmask = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * (gr ** 2)))
            im += gmask[:, :, None] * rng.uniform(95.0, 155.0)
            im += np_rng.normal(0.0, 4.0, im.shape)
            frames.append(np.clip(im, 0, 255).astype(np.uint8))

        t0 = time.perf_counter()
        rpca = rpca_specular_separation(frames)
        rpca_ms.append((time.perf_counter() - t0) * 1000.0)
        if seq_i == 0:
            saved_sample_triplet = render_rpca_triplet(rpca)

        med_img = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
        raw_img = rpca['orig_bgr']
        dif_img = rpca['diffuse_bgr']

        def _psnr(a, b):
            mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
            return 10.0 * math.log10(255.0 * 255.0 / max(1e-6, mse))

        def _sticker_de(a, b):
            errs = []
            for idx in range(9):
                r, c = divmod(idx, 3)
                pa = np.mean(a[r*80+20:(r+1)*80-20, c*80+20:(c+1)*80-20].reshape(-1, 3), axis=0)
                pb = np.mean(b[r*80+20:(r+1)*80-20, c*80+20:(c+1)*80-20].reshape(-1, 3), axis=0)
                errs.append(ciede2000(bgr2lab(tuple(pa)), bgr2lab(tuple(pb))))
            return float(np.mean(errs))

        psnr_raw.append(_psnr(raw_img, clean))
        psnr_med.append(_psnr(med_img, clean))
        psnr_rpca.append(_psnr(dif_img, clean))
        de_raw.append(_sticker_de(raw_img, clean))
        de_med.append(_sticker_de(med_img, clean))
        de_rpca.append(_sticker_de(dif_img, clean))

    if saved_sample_triplet is not None:
        cv2.imwrite(os.path.join(ROOT_DIR, 'reports', 'rpca_demo_triplet.jpg'), saved_sample_triplet)

    # Multi-View Photometric Gain Compensation across 30 6-face mixed-exposure cubes
    std_bef, std_aft, gain_pcts, gain_ms = [], [], [], []
    for _ in range(n_cubes_gain):
        gt, _ = generate_scramble(20)
        tex_by_face = {}
        for fi, f in enumerate(FACE_ORDER):
            labels = [FACE_TO_IDX[ch] for ch in gt[fi*9:fi*9+9]]
            tex = np.full((240, 240, 3), 24, dtype=np.uint8)
            for idx, c_id in enumerate(labels):
                r, c = divmod(idx, 3)
                _draw_rounded_rect(tex, c*80+7, r*80+7, (c+1)*80-7, (r+1)*80-7, 9, CUBE_PALETTES_BGR[0][c_id])
            # Different exposure & tint per face (simulates handheld scanning!)
            face_gain = np.array([rng.uniform(0.75, 1.25), rng.uniform(0.80, 1.20), rng.uniform(0.75, 1.25)])
            tex_by_face[f] = np.clip(tex.astype(np.float32) * face_gain[None, None, :], 0, 255).astype(np.uint8)

        t0 = time.perf_counter()
        _, _, gstat = compensate_multiview_gain(tex_by_face, gt)
        gain_ms.append((time.perf_counter() - t0) * 1000.0)
        std_bef.append(gstat['cross_face_std_before'])
        std_aft.append(gstat['cross_face_std_after'])
        gain_pcts.append(gstat['consistency_gain_pct'])

    return {
        'psnr_raw_db': round(float(np.mean(psnr_raw)), 2),
        'psnr_median_db': round(float(np.mean(psnr_med)), 2),
        'psnr_rpca_db': round(float(np.mean(psnr_rpca)), 2),
        'sticker_de_raw': round(float(np.mean(de_raw)), 2),
        'sticker_de_median': round(float(np.mean(de_med)), 2),
        'sticker_de_rpca': round(float(np.mean(de_rpca)), 2),
        'rpca_latency_ms': round(float(np.mean(rpca_ms)), 1),
        'gain_std_before': round(float(np.mean(std_bef)), 2),
        'gain_std_after': round(float(np.mean(std_aft)), 2),
        'gain_consistency_pct': round(float(np.mean(gain_pcts)), 1),
        'gain_latency_ms': round(float(np.mean(gain_ms)), 2),
    }


def benchmark_pillar3_tta(n_test_cubes=40):
    """
    Prove Zero-Annotation Group-Theory Self-Supervised TTA on an UNSEEN OOD worn cube
    under extreme warm tungsten lighting!
      - Evaluate Before TTA (0-shot): RoI-Net Direct vs RoI-Net + Group ECC
      - Adapt strictly using Group-Theory ECC verified pseudo-labels (ZERO ground-truth access!)
        on 1 cube (1-shot TTA) and 3 cubes (3-shot TTA)
      - Re-evaluate on the exact same 40 held-out OOD test cubes!
    """
    OOD_WORN_PALETTE = [
        (195, 206, 218),  # warm off-white
        (42, 46, 170),    # dull crimson red
        (72, 134, 62),    # muted olive green
        (46, 178, 212),   # warm mustard yellow
        (42, 86, 198),    # reddish-orange (hardest red/orange confusion!)
        (150, 74, 42),    # dim navy blue
    ]

    clf = NeuralColorClassifier(DEFAULT_ROI_WEIGHTS)
    rng = random.Random(3030)
    np_rng = np.random.default_rng(3030)

    def _make_ood_cube():
        gt, _ = generate_scramble(20)
        w_can, w_rot = {}, {}
        for fi, f in enumerate(FACE_ORDER):
            labels = [FACE_TO_IDX[ch] for ch in gt[fi*9:fi*9+9]]
            tex = np.full((240, 240, 3), 24, dtype=np.uint8)
            for idx, c_id in enumerate(labels):
                r, c = divmod(idx, 3)
                base = OOD_WORN_PALETTE[c_id]
                col = tuple(int(np.clip(ch + rng.uniform(-10, 10), 0, 255)) for ch in base)
                _draw_rounded_rect(tex, c*80+7, r*80+7, (c+1)*80-7, (r+1)*80-7, 10, col)
            # Extreme warm tungsten + mild uneven exposure per face
            gains = np.array([rng.uniform(0.60, 0.78), rng.uniform(0.88, 1.00), rng.uniform(1.08, 1.24)], dtype=np.float32)
            alpha = rng.uniform(0.68, 1.05)
            im = np.clip(tex.astype(np.float32) * gains * alpha + np_rng.normal(0, 6, tex.shape), 0, 255).astype(np.uint8)
            w_can[f] = im
            w_rot[f] = rotate_texture_cw90(im, rng.randrange(4))
        return gt, w_can, w_rot

    adapt_cubes = [_make_ood_cube() for _ in range(3)]
    test_cubes = [_make_ood_cube() for _ in range(n_test_cubes)]

    def _eval_test():
        dir_exact, ecc_exact, cells_ok, ro_err, ro_tot, ents = 0, 0, 0, 0, 0, []
        for gt, w_can, w_rot in test_cubes:
            out_c = clf.predict_batch([w_can[f] for f in FACE_ORDER], use_tta=True)
            pred_dir = ''.join(''.join(o['faces_9']) for o in out_c)
            if pred_dir == gt:
                dir_exact += 1
            for i in range(54):
                if i % 9 == 4:
                    continue
                if pred_dir[i] == gt[i]:
                    cells_ok += 1
                if gt[i] in ('R', 'L'):
                    ro_tot += 1
                    if pred_dir[i] != gt[i]:
                        ro_err += 1
            ents.extend([float(np.mean(o['entropy_9'])) for o in out_c])

            out_r = clf.predict_batch([w_rot[f] for f in FACE_ORDER], use_tta=True)
            lp = {f: out_r[fi]['log_probs_9x6'] for fi, f in enumerate(FACE_ORDER)}
            res = solve_neural_joint_map(lp, time_budget_s=0.35)
            if res.get('state') == gt:
                ecc_exact += 1

        return {
            'direct_cube_exact': round(100.0 * dir_exact / n_test_cubes, 1),
            'ecc_cube_exact': round(100.0 * ecc_exact / n_test_cubes, 1),
            'direct_sticker_acc': round(100.0 * cells_ok / (n_test_cubes * 48), 2),
            'direct_ro_err': round(100.0 * ro_err / max(1, ro_tot), 2),
            'mean_entropy': round(float(np.mean(ents)), 3),
        }

    # 0-shot (Before TTA)
    clf.tta.reset()
    res_0 = _eval_test()

    # Self-supervised adaptation strictly via Group-Theory ECC (NO ground truth used!)
    def _adapt_one(w_rot):
        out_r = clf.predict_batch([w_rot[f] for f in FACE_ORDER], use_tta=True)
        lp = {f: out_r[fi]['log_probs_9x6'] for fi, f in enumerate(FACE_ORDER)}
        embs = {f: out_r[fi]['embeds_9x256'] for fi, f in enumerate(FACE_ORDER)}
        sol = solve_neural_joint_map(lp, time_budget_s=0.40)
        if sol.get('ok') and sol.get('orientation_alignment', {}).get('ok'):
            clf.tta.adapt_from_verified_cube(embs, sol['state'], sol['orientation_alignment'].get('rotations'))
            return True
        return False

    t0 = time.perf_counter()
    _adapt_one(adapt_cubes[0][2])
    tta_adapt_ms = (time.perf_counter() - t0) * 1000.0
    res_1 = _eval_test()

    _adapt_one(adapt_cubes[1][2])
    _adapt_one(adapt_cubes[2][2])
    res_3 = _eval_test()

    return {
        '0_shot_before_tta': res_0,
        '1_shot_self_sup_tta': res_1,
        '3_shot_self_sup_tta': res_3,
        'tta_adapt_ms': round(tta_adapt_ms, 1),
    }


def verify_end_to_end_integration():
    """Verify full integrated CameraScanner + all 3 pillars on a real cube photo + full 6-face session."""
    scanner = CameraScanner()
    st = scanner.get_status()
    assert st['yolo_available'] and st['neural_color_available']
    json.dumps(st)

    # 1. Real GAN cube photo through 16-pt refiner + SE(3) + RoI-Net
    real_p = '/home/svania/.gemini/antigravity/brain/2e9540e0-343b-4252-835f-d3bc6f8f090e/.user_uploaded/media_1798260016287_2ca4ec0b.jpg'
    real_gan_ok = None
    if os.path.exists(real_p):
        im = cv2.imread(real_p)
        h, w = im.shape[:2]
        im = cv2.resize(im[int(h*0.17):int(h*0.83), int(w*0.06):int(w*0.80)], (640, 480))
        w_im, q, _ = scanner._detect_with_yolo(im, conf_thresh=0.45)
        assert w_im is not None
        g16 = refine_cube_grid_16pt(im, q, warped=w_im)
        assert g16['ok'], "16-pt refiner should lock on real GAN cube!"
        p16 = scanner._se3_filter.update(estimate_cube_pose_16pt(g16['pts16_img'], scanner._cam_K, scanner._cam_dist))
        pred = scanner._roi_net.predict_one(w_im)
        real_gan_ok = {
            'refined_16pt': g16['ok'],
            'seam_inliers': g16['seam_inliers'],
            'reproj_err_px': p16['reproj_err_px'],
            'pred9': ''.join(pred['faces_9']),
            'valid_prob': round(pred['valid_prob'], 4),
        }

    # 2. Full 6-face auto-scan -> RPCA -> Neural Joint MAP -> Gain Comp -> TTA
    rng = random.Random(909)
    np_rng = np.random.default_rng(909)
    gt, _ = generate_scramble(20)
    quad_dummy = np.array([[180, 100], [420, 100], [420, 340], [180, 340]], dtype=np.float32)
    scanner.yolo_conf = 0.93
    scanner.detected = True

    for fi, f in enumerate(FACE_ORDER):
        labels = [FACE_TO_IDX[ch] for ch in gt[fi*9:fi*9+9]]
        w_img, _ = render_synthetic_warped_face(rng, np_rng, labels_9=labels, lighting_mode='mixed', jitter_px=7.0)
        w_rot = rotate_texture_cw90(w_img, rng.randrange(4))
        pred = scanner._roi_net.predict_one(w_rot)
        scanner._latest_warped = w_rot
        for _ in range(5):
            scanner._texture_pool.push(f'single_{f}', w_rot)
            scanner._update_preview(w_rot, False, neural_pred=pred)
            scanner._process_auto_scan(quad_dummy)

    logits_snap = scanner.get_neural_logits_snapshot()
    embeds_snap = scanner.get_neural_embeds_snapshot()
    sol = solve_neural_joint_map(logits_snap, time_budget_s=0.45)
    assert sol['ok'] and sol['state'] == gt
    gain_res = scanner.apply_multiview_gain_compensation(sol['state'])
    tta_ok = scanner.adapt_tta_from_verified_cube(embeds_snap, sol['state'], sol['orientation_alignment'].get('rotations'))
    assert gain_res['ok'] and tta_ok
    assert scanner.get_rpca_jpeg() is not None
    assert len(scanner.face_textures_jpeg) == 6
    assert validate_and_solve(sol['state'])['ok']

    return {
        'real_gan_e2e': real_gan_ok,
        'full_session_exact': True,
        'rpca_triplet_bytes': len(scanner.get_rpca_jpeg()),
        'gain_consistency_pct': gain_res['consistency_gain_pct'],
        'tta_adapted_cubes': scanner._roi_net.tta.adapted_cubes,
    }


def main():
    print('=== Running Pillar 1: 16-pt Geometry + SE(3) Lie-Group Filter ===')
    p1 = benchmark_pillar1_geometry(n_poses=80)
    print(json.dumps(p1, indent=2))

    print('\n=== Running Pillar 2: Fast IALM-RPCA Specular Separation + Multi-View Gain ===')
    p2 = benchmark_pillar2_photometric(n_seqs=40, n_cubes_gain=30)
    print(json.dumps(p2, indent=2))

    print('\n=== Running Pillar 3: Group-Theory Self-Supervised TTA (OOD Unseen Cube) ===')
    p3 = benchmark_pillar3_tta(n_test_cubes=40)
    print(json.dumps(p3, indent=2))

    print('\n=== Running End-to-End Integration Check ===')
    e2e = verify_end_to_end_integration()
    print(json.dumps(e2e, indent=2))

    # Save report markdown
    out_md = os.path.join(ROOT_DIR, 'reports', 'cv_flagship_benchmark.md')
    md = f"""# Cube 3D — 3-Pillar CV Flagship Quantitative Benchmark

## Pillar 1: Sub-Pixel 16-Point Grid Refinement + SE(3) Lie-Group Filter
- 16-pt Sub-pixel Lock Rate: **{p1['refined_lock_rate']}%** (latency **{p1['latency_ms']} ms**)
- Corner Localization Error (under $\\sigma=3.5$ px YOLO noise): **{p1['corner_err_4pt_px']} px → {p1['corner_err_16pt_px']} px**
- 6DoF Rotation Error: **{p1['rot_err_4pt_deg']}° → {p1['rot_err_16pt_deg']}°**
- 6DoF Translation Error: **{p1['trans_err_4pt_mm']} mm → {p1['trans_err_16pt_mm']} mm**
- SE(3) Steady-Hold RMS Angular Jitter: **{p1['se3_raw_jitter_deg']}° → {p1['se3_filt_jitter_deg']}° ({p1['jitter_reduction_x']}× smoother)**

## Pillar 2: Multi-Frame Fast IALM-RPCA Specular Separation + Multi-View Gain Compensation
- Moving Specular Glare Removal (7-frame sequences, latency **{p2['rpca_latency_ms']} ms**):
  - PSNR vs Clean Albedo: Raw **{p2['psnr_raw_db']} dB** → Temporal Median **{p2['psnr_median_db']} dB** → **RPCA Diffuse L {p2['psnr_rpca_db']} dB**
  - Sticker Color Error (CIEDE2000 $\\Delta E$): Raw **{p2['sticker_de_raw']}** → Median **{p2['sticker_de_median']}** → **RPCA {p2['sticker_de_rpca']}**
- Cross-Face Multi-View Gain Compensation (6-face mixed exposure, latency **{p2['gain_latency_ms']} ms**):
  - Same-Color Cross-Face Std: **{p2['gain_std_before']} → {p2['gain_std_after']} (+{p2['gain_consistency_pct']}% consistency)**

## Pillar 3: Zero-Annotation Group-Theory Self-Supervised TTA (OOD Unseen Worn Cube + Extreme Warm Light, 40 Test Cubes)
| Stage | Direct 54/54 Cube Exact | Direct Sticker Acc | Direct Red/Orange Err | Mean Entropy | + Group ECC 54/54 Exact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0-shot (Before TTA)** | {p3['0_shot_before_tta']['direct_cube_exact']}% | {p3['0_shot_before_tta']['direct_sticker_acc']}% | {p3['0_shot_before_tta']['direct_ro_err']}% | {p3['0_shot_before_tta']['mean_entropy']} | **{p3['0_shot_before_tta']['ecc_cube_exact']}%** |
| **1-shot Group-Theory TTA** | **{p3['1_shot_self_sup_tta']['direct_cube_exact']}%** | **{p3['1_shot_self_sup_tta']['direct_sticker_acc']}%** | **{p3['1_shot_self_sup_tta']['direct_ro_err']}%** | {p3['1_shot_self_sup_tta']['mean_entropy']} | **{p3['1_shot_self_sup_tta']['ecc_cube_exact']}%** |
| **3-shot Group-Theory TTA** | **{p3['3_shot_self_sup_tta']['direct_cube_exact']}%** | **{p3['3_shot_self_sup_tta']['direct_sticker_acc']}%** | **{p3['3_shot_self_sup_tta']['direct_ro_err']}%** | {p3['3_shot_self_sup_tta']['mean_entropy']} | **{p3['3_shot_self_sup_tta']['ecc_cube_exact']}%** |
"""
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f'\nSaved flagship benchmark report to {out_md}')


if __name__ == '__main__':
    main()
