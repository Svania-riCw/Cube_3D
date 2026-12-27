#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Honest Quantitative & Zero-Shot Real-World Evaluation Suite for Track A2 & Track A1:
  - Track A2: Closed-Loop 3D AR Coach (Slice-Wise Optical Flow + Neural Cayley Decoder + Wrong-Move Catch & Replan)
  - Track A1: Dense NOCS + Hand-Occlusion Visibility Segmentation + RANSAC-PnP + 54-Slot Incremental 3D Reconstruction
              + Honest Zero-Shot Real-Hand Test (visualized to reports/a1_nocs_real_zeroshot.jpg)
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

from ar_guide import CUBE_HALF_MM, load_camera_intrinsics
from closed_loop_coach import (
    ALL_18_MOVES,
    FACE_SLICE_OFFSET,
    ClosedLoopARCoach,
    SliceOpticalFlowEstimator,
)
from cube_model import FACE_ORDER, SOLVED_STATE, apply_move, apply_moves, generate_scramble, validate_and_solve
from generate_yolo_dataset import _rot_matrix
from neural_color_net import DEFAULT_ROI_WEIGHTS, FACE_TO_IDX, NeuralColorClassifier
from nocs_cube_net import (
    CUBE_ROTATIONS_24,
    DEFAULT_NOCS_WEIGHTS,
    IncrementalCube3DReconstructor,
    NOCSInferenceEngine,
)
from train_neural_color_net import render_synthetic_warped_face
from train_nocs_cube import render_nocs_sample
from triface_engine import rotate_texture_cw90


def _rot_err_sym_deg(R_pred, R_gt):
    """Minimum 3D angular error across the 24 proper cube symmetries (standard NOCS symmetric ADD-S metric)."""
    best = 180.0
    for Q in CUBE_ROTATIONS_24:
        dR = (R_pred @ Q).T @ R_gt
        tr = float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
        ang = math.degrees(math.acos(tr))
        if ang < best:
            best = ang
    return best


def benchmark_a2_closed_loop_coach(roi_clf):
    """Evaluate Track A2: Slice-Wise Optical Flow + Neural Cayley Correct/Wrong-Move Catch & Replan."""
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)

    # 1. Slice-Wise Optical Flow Accuracy (60 synthetic 5-frame sliding-slice animations)
    sf = SliceOpticalFlowEstimator()
    slice_moves = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'", 'F', "F'"]
    sf_hits = 0
    sf_lat = []
    for i in range(60):
        mv = slice_moves[i % len(slice_moves)]
        base_img, _ = render_synthetic_warped_face(rng, np_rng, lighting_mode='neutral', jitter_px=0.0, allow_finger=False)
        sf.reset()
        # Generate 5 smooth frames where ONLY the target slice moves by 5px/frame!
        for step_k in range(5):
            fr = base_img.copy()
            shift = step_k * 6
            if mv == 'U':
                fr[0:80, :] = np.roll(base_img[0:80, :], -shift, axis=1)
            elif mv == "U'":
                fr[0:80, :] = np.roll(base_img[0:80, :], shift, axis=1)
            elif mv == 'D':
                fr[160:240, :] = np.roll(base_img[160:240, :], shift, axis=1)
            elif mv == "D'":
                fr[160:240, :] = np.roll(base_img[160:240, :], -shift, axis=1)
            elif mv == 'R':
                fr[:, 160:240] = np.roll(base_img[:, 160:240], -shift, axis=0)
            elif mv == "R'":
                fr[:, 160:240] = np.roll(base_img[:, 160:240], shift, axis=0)
            elif mv == 'L':
                fr[:, 0:80] = np.roll(base_img[:, 0:80], shift, axis=0)
            elif mv == "L'":
                fr[:, 0:80] = np.roll(base_img[:, 0:80], -shift, axis=0)
            elif mv == 'F':
                M = cv2.getRotationMatrix2D((120, 120), -step_k * 8.0, 1.0)
                fr = cv2.warpAffine(base_img, M, (240, 240))
            elif mv == "F'":
                M = cv2.getRotationMatrix2D((120, 120), step_k * 8.0, 1.0)
                fr = cv2.warpAffine(base_img, M, (240, 240))
            t0 = time.perf_counter()
            sf.update(fr)
            sf_lat.append((time.perf_counter() - t0) * 1000.0)
        if sf.last_dominant_local == mv:
            sf_hits += 1

    # 2. Full Closed-Loop AR Coach: 60 Correct Moves + 60 Deliberate Wrong Moves + 120 Idle Frames
    coach = ClosedLoopARCoach(confirm_frames=3, ll_margin=4.2)
    correct_ok = 0
    wrong_caught_ok = 0
    wrong_replan_valid = 0
    idle_false_triggers = 0
    coach_lat = []

    def _pick_observable_face(state_before, mv):
        after = apply_move(state_before, mv)
        cands = []
        for f in FACE_ORDER:
            off = FACE_SLICE_OFFSET[f]
            if state_before[off:off + 9] != after[off:off + 9]:
                cands.append(f)
        return rng.choice(cands) if cands else 'F'

    t_sim = 100.0
    for ep in range(60):
        st0, _ = generate_scramble(18)
        sol = validate_and_solve(st0)
        moves = [s['notation'] for s in sol['steps']]
        target_mv = moves[0]

        # Pick an observable face + arbitrary 90-deg grip rotation!
        vis_f = _pick_observable_face(st0, target_mv)
        grip_rot = rng.randrange(4)
        coach.start(st0, moves, step_index=0, solver_method='kociemba')

        # Feed 2 idle frames (no move) -> verify ZERO false triggers!
        off = FACE_SLICE_OFFSET[vis_f]
        pre_labels = [FACE_TO_IDX[ch] for ch in st0[off:off + 9]]
        for _ in range(2):
            w_pre, _ = render_synthetic_warped_face(rng, np_rng, labels_9=pre_labels, lighting_mode='mixed', jitter_px=6.0)
            w_pre_rot = rotate_texture_cw90(w_pre, grip_rot)
            p_pre = roi_clf.predict_one(w_pre_rot)
            t_sim += 0.05
            t0 = time.perf_counter()
            ev = coach.update(w_pre_rot, p_pre['colors_9'], log_probs_9x6=p_pre['log_probs_9x6'], now=t_sim)
            coach_lat.append((time.perf_counter() - t0) * 1000.0)
            if ev is not None:
                idle_false_triggers += 1

        # Case A: Execute CORRECT move!
        st_corr = apply_move(st0, target_mv)
        post_labels = [FACE_TO_IDX[ch] for ch in st_corr[off:off + 9]]
        ev_hit = None
        for _ in range(4):
            w_post, _ = render_synthetic_warped_face(rng, np_rng, labels_9=post_labels, lighting_mode='mixed', jitter_px=6.0)
            w_post_rot = rotate_texture_cw90(w_post, grip_rot)
            p_post = roi_clf.predict_one(w_post_rot)
            t_sim += 0.05
            ev = coach.update(w_post_rot, p_post['colors_9'], log_probs_9x6=p_post['log_probs_9x6'], now=t_sim)
            if ev is not None:
                ev_hit = ev
                break
        if ev_hit and ev_hit['kind'] == 'correct' and ev_hit['move'] == target_mv:
            correct_ok += 1

        # Case B: Reset to st0 and execute a DELIBERATE WRONG observable move!
        wrong_cands = []
        for mv in ALL_18_MOVES:
            if mv == target_mv:
                continue
            st_w = apply_move(st0, mv)
            # Ensure wrong move has a DISTINCT visible face pattern from both STAY and target_mv
            if st_w[off:off + 9] != st0[off:off + 9] and st_w[off:off + 9] != st_corr[off:off + 9]:
                wrong_cands.append(mv)
        wrong_mv = rng.choice(wrong_cands)
        st_wrong = apply_move(st0, wrong_mv)
        coach.start(st0, moves, step_index=0, solver_method='kociemba')
        t_sim += 1.0
        # Prime grip rotation with 1 pre-move frame
        w_p, _ = render_synthetic_warped_face(rng, np_rng, labels_9=pre_labels, lighting_mode='mixed', jitter_px=6.0)
        w_p_r = rotate_texture_cw90(w_p, grip_rot)
        pp = roi_clf.predict_one(w_p_r)
        coach.update(w_p_r, pp['colors_9'], log_probs_9x6=pp['log_probs_9x6'], now=t_sim)

        wrong_labels = [FACE_TO_IDX[ch] for ch in st_wrong[off:off + 9]]
        ev_w = None
        for _ in range(4):
            w_w, _ = render_synthetic_warped_face(rng, np_rng, labels_9=wrong_labels, lighting_mode='mixed', jitter_px=6.0)
            w_w_r = rotate_texture_cw90(w_w, grip_rot)
            pw = roi_clf.predict_one(w_w_r)
            t_sim += 0.05
            ev = coach.update(w_w_r, pw['colors_9'], log_probs_9x6=pw['log_probs_9x6'], now=t_sim)
            if ev is not None:
                ev_w = ev
                break
        if ev_w and ev_w['kind'] == 'wrong_replanned' and ev_w['actual_move'] == wrong_mv:
            wrong_caught_ok += 1
            if apply_moves(st_wrong, ev_w['new_moves']) == SOLVED_STATE:
                wrong_replan_valid += 1

    return {
        'slice_flow_acc_pct': round(100.0 * sf_hits / 60.0, 1),
        'slice_flow_latency_ms': round(float(np.mean(sf_lat[5:])), 2),
        'correct_move_advance_acc_pct': round(100.0 * correct_ok / 60.0, 1),
        'wrong_move_catch_acc_pct': round(100.0 * wrong_caught_ok / 60.0, 1),
        'wrong_move_replan_valid_pct': round(100.0 * wrong_replan_valid / 60.0, 1),
        'idle_false_trigger_rate_pct': round(100.0 * idle_false_triggers / 120.0, 2),
        'coach_update_latency_ms': round(float(np.mean(coach_lat[5:])), 2),
    }


def benchmark_a1_nocs(roi_clf):
    """Evaluate Track A1: Dense NOCS + Hand-Occlusion 6DoF + Incremental 3D Reconstruction + Zero-Shot Real Hands."""
    nocs_eng = NOCSInferenceEngine(DEFAULT_NOCS_WEIGHTS)
    K, dist, _ = load_camera_intrinsics(640, 480)
    dist_zero = np.zeros((4, 1), dtype=np.float64)

    # Warmup
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        nocs_eng.predict(dummy, K, dist_zero)

    # 1. Single-frame Dense NOCS & Hand-Occlusion 6DoF (50 clean + 50 heavily hand-occluded)
    rng = random.Random(4040)
    np_rng = np.random.default_rng(4040)

    def _eval_split(force_occ, n_imgs=50):
        ious, mae_mm, rot_errs, trans_errs, lats = [], [], [], [], []
        locks = 0
        for _ in range(n_imgs):
            im, gt_nocs, gt_mask, _, meta = render_nocs_sample(rng, np_rng, K=K, force_positive=True, force_occlusion=force_occ)
            t0 = time.perf_counter()
            out = nocs_eng.predict(im, K, dist_zero)
            lats.append((time.perf_counter() - t0) * 1000.0)

            pm = (out['vis_prob'] >= 0.5).astype(np.float32)
            inter = float(np.sum(pm * gt_mask))
            union = float(np.sum((pm + gt_mask) > 0.5))
            ious.append(inter / max(1.0, union))

            fg = gt_mask > 0.5
            if fg.any():
                err_mm = np.linalg.norm((out['nocs_xyz'] - gt_nocs) * CUBE_HALF_MM, axis=0)
                mae_mm.append(float(np.mean(err_mm[fg])))

            p = out['pose']
            if p.get('ok'):
                locks += 1
                rot_errs.append(_rot_err_sym_deg(p['R'], meta['R']))
                trans_errs.append(float(np.linalg.norm(p['tvec'] - meta['tvec'])))

        return {
            'mask_iou_pct': round(100.0 * float(np.mean(ious)), 1),
            'nocs_3d_err_mm': round(float(np.mean(mae_mm)), 2),
            'pnp_lock_rate_pct': round(100.0 * locks / n_imgs, 1),
            'median_rot_err_deg': round(float(np.median(rot_errs)), 2) if rot_errs else -1.0,
            'median_trans_err_mm': round(float(np.median(trans_errs)), 2) if trans_errs else -1.0,
            'latency_ms': round(float(np.mean(lats)), 2),
        }

    split_clean = _eval_split(force_occ=False, n_imgs=50)
    split_occ = _eval_split(force_occ=True, n_imgs=50)

    # 2. Unconstrained Hand-Occluded Tumbling Video -> 54-Slot Incremental 3D Reconstruction (20 cubes)
    # Each cube is tumbled across 8 corner viewpoints (showing 3 faces each, with gripping fingers every frame!)
    tumble_views = [
        (32,  38,   0), (32, 128,  10), (32, -142, -10), (32, -52,  15),
        (-32, 38, -10), (-32, 128,  5), (-32, -142,  15), (-32, -52, -15),
        (25,  45,  45), (-25, 135, -35), (28, -135, 30), (-28, -45, -30),
    ]
    n_seq = 20
    seq_full_cov = 0
    seq_exact_54 = 0
    seq_frames_used = []
    recon = IncrementalCube3DReconstructor(roi_clf)

    for _ in range(n_seq):
        gt_state, _ = generate_scramble(20)
        exact_cols = {
            f: [FACE_TO_IDX[ch] for ch in gt_state[fi * 9:fi * 9 + 9]]
            for fi, f in enumerate(FACE_ORDER)
        }
        recon.reset()
        for f_step, (pi, ya, ro) in enumerate(tumble_views * 2):  # up to 24 frames
            R_v = _rot_matrix(pi + rng.uniform(-6, 6), ya + rng.uniform(-6, 6), ro + rng.uniform(-8, 8))
            t_v = np.array([[rng.uniform(-18, 18)], [rng.uniform(-15, 15)], [rng.uniform(230, 310)]], dtype=np.float64)
            im, _, _, _, _ = render_nocs_sample(
                rng, np_rng, K=K, force_positive=True, force_occlusion=True,
                exact_face_colors=exact_cols, exact_pose=(R_v, t_v),
            )
            out = nocs_eng.predict(im, K, dist_zero)
            prog = recon.fuse_frame(im, out, K, dist_zero)
            if prog['ready']:
                seq_frames_used.append(f_step + 1)
                break
        if recon.get_progress()['ready']:
            seq_full_cov += 1
            sol = recon.solve_cube()
            if sol.get('ok') and sol.get('state') == gt_state:
                seq_exact_54 += 1

    # 3. HONEST ZERO-SHOT REAL-HAND TEST (real saved photos NEVER seen during NOCS training!)
    real_cases = [
        ('demo_orange_real_hand', os.path.join(ROOT_DIR, 'demo-calibrate-mode.jpg'), False),
        ('demo_yellow_real_hand', os.path.join(ROOT_DIR, 'demo-calibrate-mode-success.jpg'), False),
        ('real_gan_white_hand', '/home/svania/.gemini/antigravity/brain/2e9540e0-343b-4252-835f-d3bc6f8f090e/.user_uploaded/media_1798260016287_2ca4ec0b.jpg', True),
        ('user_faces_no_cube', '/home/svania/.gemini/antigravity/brain/96013e91-ff62-4108-ba29-db81e179e1c3/.user_uploaded/media_1798294291485_95b1d8bb.jpg', 'webcam'),
    ]
    real_results = []
    vis_tiles = []
    for tag, path, crop_mode in real_cases:
        if not os.path.exists(path):
            continue
        im = cv2.imread(path)
        h, w = im.shape[:2]
        if crop_mode is True:
            im = cv2.resize(im[int(h * 0.17):int(h * 0.83), int(w * 0.06):int(w * 0.80)], (640, 480))
        elif crop_mode == 'webcam':
            im = cv2.resize(im[int(h * 0.135):int(h * 0.40), int(w * 0.125):int(w * 0.305)], (640, 480))
        else:
            im = cv2.resize(im, (640, 480))

        out = nocs_eng.predict(im, K, dist_zero)
        vp = out['vis_prob']
        fg_ratio = float(np.mean(vp >= 0.5))
        p = out['pose']
        real_results.append({
            'tag': tag,
            'fg_mask_pct': round(100.0 * fg_ratio, 2),
            'pnp_ok': bool(p.get('ok')),
            'inliers': p.get('inliers', 0),
            'reproj_err_px': p.get('reproj_err_px', -1.0),
        })

        # Build visual overlay tile: Input | Predicted Unoccluded Mask | Predicted NOCS XYZ RGB
        vp_up = cv2.resize(vp, (320, 240))
        nocs_rgb = np.clip((np.transpose(out['nocs_xyz'], (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        nocs_rgb = cv2.resize(nocs_rgb, (320, 240), interpolation=cv2.INTER_NEAREST)
        nocs_rgb[vp_up < 0.5] = 18
        im_s = cv2.resize(im, (320, 240))
        mask_vis = cv2.applyColorMap((vp_up * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        row = np.hstack([im_s, mask_vis, nocs_rgb])
        cv2.putText(row, f"{tag} | mask={100*fg_ratio:.1f}% | PnP={p.get('ok')}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 130), 2, cv2.LINE_AA)
        vis_tiles.append(row)

    if vis_tiles:
        cv2.imwrite(os.path.join(ROOT_DIR, 'reports', 'a1_nocs_real_zeroshot.jpg'), np.vstack(vis_tiles))

    return {
        'clean_1_2_3_face': split_clean,
        'hand_occluded_1_2_3_face': split_occ,
        'incremental_3d_tumble': {
            'full_coverage_pct': round(100.0 * seq_full_cov / n_seq, 1),
            'exact_54_cube_pct': round(100.0 * seq_exact_54 / n_seq, 1),
            'avg_frames_to_54': round(float(np.mean(seq_frames_used)), 1) if seq_frames_used else -1.0,
        },
        'zero_shot_real_hands': real_results,
    }


def main():
    roi_clf = NeuralColorClassifier(DEFAULT_ROI_WEIGHTS)

    print('=== Evaluating Track A2: Closed-Loop 3D AR Coach ===')
    a2 = benchmark_a2_closed_loop_coach(roi_clf)
    print(json.dumps(a2, indent=2))

    print('\n=== Evaluating Track A1: Dense NOCS + Hand Occlusion + Incremental 3D ===')
    a1 = benchmark_a1_nocs(roi_clf)
    print(json.dumps(a1, indent=2))

    out_path = os.path.join(ROOT_DIR, 'reports', 'a1_a2_evaluation.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'track_a2': a2, 'track_a1': a1}, f, indent=2, ensure_ascii=False)
    print(f'\nSaved full A1 & A2 evaluation to {out_path}')


if __name__ == '__main__':
    main()
