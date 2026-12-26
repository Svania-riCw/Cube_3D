#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Color Constancy (White-Patch Adaptation) + Global 6x9 Constrained Optimal Color Assignment.

Given raw BGR samples for all 54 stickers across the 6 faces (with the 6 center
stickers serving as known face-color anchors under the current room lighting),
this module:
  1. Applies diagonal White-Patch chromatic adaptation using the White (U) center
     to cancel warm/cool room illumination shifts.
  2. Converts all 54 stickers to CIE L*a*b* perceptual color space.
  3. Solves a globally optimal 48x48 linear assignment problem (Hungarian algorithm,
     scipy.optimize.linear_sum_assignment) with iterative centroid refinement so
     every color receives STRICTLY 9 stickers (1 center + 8 non-centers).
  4. Compares against standard greedy per-sticker CIEDE2000 classification to
     report rescued red/orange/yellow/white misclassifications.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_model import COLOR_NAME_ZH, FACE_ORDER
from helpers import bgr2lab, ciede2000


def _estimate_neutral_white(bgr_list_54):
    """
    Estimate the scene white point from non-center neutral white stickers instead of
    the U center cap (which often carries a colored brand logo like the blue GAN logo).
    Selects the top 6 brightest low-chroma non-center stickers and takes their median BGR.
    """
    candidates = []
    for idx, bgr in enumerate(bgr_list_54):
        if idx % 9 == 4:
            continue
        b, g, r = float(bgr[0]), float(bgr[1]), float(bgr[2])
        luma = (b + g + r) / 3.0
        chroma = max(b, g, r) - min(b, g, r)
        # High brightness & low saturation -> true neutral white sticker
        score = luma - 1.5 * chroma
        candidates.append((score, (b, g, r)))
    candidates.sort(key=lambda item: item[0], reverse=True)
    top = np.array([c[1] for c in candidates[:6]], dtype=np.float64)
    med = np.median(top, axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def _apply_white_balance(bgr_list_54, white_bgr):
    """
    Gentle diagonal Von Kries / White-Patch chromatic adaptation in BGR space.
    Clamps per-channel gains to [0.80, 1.25] so illuminant tint is corrected
    without over-distorting hue boundaries (e.g. red vs orange vs blue).
    """
    wb = np.array(white_bgr, dtype=np.float64)
    wb = np.maximum(wb, 25.0)
    target = float(np.mean(wb))  # preserve overall exposure, only balance chromaticity!
    gains = np.clip(target / wb, 0.80, 1.25)

    adapted = []
    for bgr in bgr_list_54:
        arr = np.clip(np.array(bgr, dtype=np.float64) * gains, 0.0, 255.0)
        adapted.append((float(arr[0]), float(arr[1]), float(arr[2])))
    return adapted, gains.tolist()


def _chroma_weighted_de(lab1, lab2):
    """
    Illumination-robust perceptual color distance:
    Under uneven indoor lighting, face tilt changes L* (brightness) strongly while
    preserving chromaticity (a*, b*). Down-weighting L* difference when both stickers
    are chromatic (high C*) cleanly separates Red vs Orange even across shaded faces,
    while preserving full L* contrast for White (low C*).
    """
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2
    c1 = (a1 * a1 + b1 * b1) ** 0.5
    c2 = (a2 * a2 + b2 * b2) ** 0.5
    if c1 > 22.0 and c2 > 22.0:
        # Both chromatic (R, L, F, B, D): suppress lighting-induced L* drift
        dl = (l1 - l2) * 0.40
        da = a1 - a2
        db = b1 - b2
        return float((dl * dl + da * da + db * db) ** 0.5)
    return float(ciede2000(lab1, lab2))


def solve_global_colors(raw_bgr_by_face, use_white_balance=True, refine_iters=3, chroma_robust=False):
    """
    Globally assign 54 raw BGR sticker readings to URFDLB using 6x9 constrained
    Hungarian optimization in CIE Lab (CIEDE2000) space.

    Parameters
    ----------
    raw_bgr_by_face : dict
        Mapping {'U': [9 BGRs], 'R': [9 BGRs], 'F': ..., 'D': ..., 'L': ..., 'B': ...}
        already rotated to canonical URFDLB face orientation.
    """
    missing_faces = [f for f in FACE_ORDER if f not in raw_bgr_by_face or len(raw_bgr_by_face[f]) != 9]
    if missing_faces:
        return {
            'ok': False,
            'error': f'需要全部 6 面的原始采样数据才能执行全局配色（缺少: {", ".join(missing_faces)}）',
        }

    # Flatten into canonical 54-slot order: U(0..8), R(9..17), F(18..26), D(27..35), L(36..44), B(45..53)
    raw_54 = []
    for f in FACE_ORDER:
        raw_54.extend(raw_bgr_by_face[f])

    # Estimate logo-free neutral white point from brightest low-chroma non-center stickers
    white_anchor = _estimate_neutral_white(raw_54)
    if use_white_balance:
        norm_54, gains = _apply_white_balance(raw_54, white_anchor)
    else:
        norm_54, gains = raw_54, [1.0, 1.0, 1.0]

    labs = [bgr2lab(bgr) for bgr in norm_54]

    # Center indices for U, R, F, D, L, B
    # Note: U center often has a colored brand logo (e.g. blue GAN logo), so anchor U
    # using our logo-free neutral white estimate instead of raw slot 4!
    center_slots = {f: i * 9 + 4 for i, f in enumerate(FACE_ORDER)}
    center_labs = {f: labs[center_slots[f]] for f in FACE_ORDER}
    wb_white_bgr = (
        tuple(float(np.clip(white_anchor[i] * gains[i], 0.0, 255.0)) for i in range(3))
        if use_white_balance else white_anchor
    )
    center_labs['U'] = bgr2lab(wb_white_bgr)

    non_center_slots = [idx for idx in range(54) if idx % 9 != 4]

    # 1. Baseline: Greedy per-sticker CIEDE2000 against the 6 center anchors
    greedy_arr = ['?'] * 54
    for f, cslot in center_slots.items():
        greedy_arr[cslot] = f

    dist_fn = _chroma_weighted_de if chroma_robust else ciede2000

    greedy_total_de = 0.0
    for slot in non_center_slots:
        best_f = None
        best_d = 1e9
        for f in FACE_ORDER:
            d = dist_fn(labs[slot], center_labs[f])
            if d < best_d:
                best_d = d
                best_f = f
        greedy_arr[slot] = best_f
        greedy_total_de += best_d

    # 2. Global 6x9 Constrained Hungarian Optimization with iterative centroid refinement
    centroids = {f: list(center_labs[f]) for f in FACE_ORDER}
    # 48 target slots: each of the 6 colors repeated 8 times
    col_labels = []
    for f in FACE_ORDER:
        col_labels.extend([f] * 8)

    assigned = {}
    global_total_de = 0.0

    for _it in range(max(1, refine_iters)):
        cost_matrix = np.zeros((48, 48), dtype=np.float64)
        for r, slot in enumerate(non_center_slots):
            lab_s = labs[slot]
            for c_idx, f in enumerate(FACE_ORDER):
                d = dist_fn(lab_s, centroids[f])
                # Fill all 8 capacity columns for color f
                cost_matrix[r, c_idx * 8:(c_idx + 1) * 8] = d

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        new_assigned = {}
        total_de = 0.0
        for r, c in zip(row_ind, col_ind):
            slot = non_center_slots[r]
            f = col_labels[c]
            new_assigned[slot] = f
            total_de += float(cost_matrix[r, c])

        global_total_de = total_de
        if new_assigned == assigned:
            break
        assigned = new_assigned

        # Update cluster centroids (anchor center sticker with weight=3 to keep clusters stable)
        for f in FACE_ORDER:
            cluster_labs = [center_labs[f]] * 3
            for slot, label in assigned.items():
                if label == f:
                    cluster_labs.append(labs[slot])
            mean_lab = np.mean(cluster_labs, axis=0)
            centroids[f] = [float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])]

    global_arr = ['?'] * 54
    for f, cslot in center_slots.items():
        global_arr[cslot] = f
    for slot, f in assigned.items():
        global_arr[slot] = f

    greedy_state = ''.join(greedy_arr)
    global_state = ''.join(global_arr)

    corrections = []
    for slot in non_center_slots:
        if greedy_arr[slot] != global_arr[slot]:
            face_key = FACE_ORDER[slot // 9]
            cell_idx = slot % 9
            corrections.append({
                'slot': slot,
                'face': face_key,
                'cell': cell_idx,
                'from': greedy_arr[slot],
                'to': global_arr[slot],
                'desc': f'{face_key}面第{cell_idx + 1}格：{COLOR_NAME_ZH[greedy_arr[slot]]} → {COLOR_NAME_ZH[global_arr[slot]]}',
            })

    greedy_counts = {f: greedy_state.count(f) for f in FACE_ORDER}
    global_counts = {f: global_state.count(f) for f in FACE_ORDER}

    # Compute final 48x6 cost matrix against refined centroids (for Joint MAP K-best swap search)
    cost_48x6 = np.zeros((48, 6), dtype=np.float64)
    for r, slot in enumerate(non_center_slots):
        lab_s = labs[slot]
        for c_idx, f in enumerate(FACE_ORDER):
            cost_48x6[r, c_idx] = dist_fn(lab_s, centroids[f])

    return {
        'ok': True,
        'state': global_state,
        'greedy_state': greedy_state,
        'corrections': corrections,
        'correction_count': len(corrections),
        'greedy_counts': greedy_counts,
        'global_counts': global_counts,
        'greedy_total_de': round(greedy_total_de, 2),
        'global_total_de': round(global_total_de, 2),
        'wb_gains_bgr': [round(g, 3) for g in gains],
        'cost_48x6': cost_48x6,
        'non_center_slots': non_center_slots,
    }
