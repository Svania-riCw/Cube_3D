#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Joint Color-Ambiguity + 4^6 Face-Orientation MAP Solver (Physics-Constrained ECC).

Problem solved:
  When a user casually spins a Rubik's cube in arbitrary order and arbitrary hand
  rotations in front of a webcam, two errors happen simultaneously:
    1. Unknown 90-deg in-plane rotation of each of the 6 scanned faces (4^6 = 4,096).
    2. 1 to 4 misclassified stickers under room lighting (typically orange<->red,
       white<->yellow, or shadowed green<->blue), causing Top-1 Hungarian coloring
       to fail Rubik's Cube group-theory solvability.

Key Insight:
  The Rubik's Cube group axioms (12 distinct valid edges, 8 distinct chiral corners,
  edge flip sum = 0 mod 2, corner twist sum = 0 mod 3, even permutation parity) act
  as an ultra-strong physical Error-Correcting Code (random coloring pass rate < 1e-8).

Algorithm:
  1. Build 3 complementary 48x6 CIE Lab (CIEDE2000) cost models from the 6 live faces:
       (a) Self-calibrated raw CIE Lab (logo-free white anchor)
       (b) Self-calibrated White-Balanced CIE Lab
       (c) User's saved calibrated palette (if available)
  2. For each model, solve Top-1 6x9 Hungarian assignment and test exact 4^6 orientation CSP.
  3. If Top-1 fails physical solvability, perform a Best-First Joint Error-Correcting
     search in ascending order of extra CIEDE2000 cost (dE):
       - Depth 1: Top-100 lowest-dE single color swaps (2 stickers fixed)
       - Depth 2: Top-80 lowest-dE 3-cycles (3 stickers fixed)
       - Depth 3: Top-220 lowest-dE disjoint double swaps (4 stickers fixed)
  4. Return the minimum-cost (MAP) physically solvable 54-sticker state + exact 6-face
     rotations, OR pinpoint the single highest-uncertainty suspect face to re-flash.
"""

import time
import numpy as np
from scipy.optimize import linear_sum_assignment

from colordetection import color_detector
from cube_model import COLOR_NAME_ZH, FACE_ORDER
from color_solver import solve_global_colors
from helpers import bgr2lab, ciede2000
from orientation_solver import solve_face_orientations

FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}
COLOR_NAME_TO_FACE = {
    'white': 'U',
    'red': 'R',
    'green': 'F',
    'yellow': 'D',
    'orange': 'L',
    'blue': 'B',
}


def _solve_saved_palette_model(raw_bgr_by_face):
    """Build a 48x6 CIEDE2000 cost matrix & Top-1 Hungarian state from saved/default palette."""
    raw_54 = []
    for f in FACE_ORDER:
        raw_54.extend(raw_bgr_by_face[f])
    labs = [bgr2lab(bgr) for bgr in raw_54]

    pal = color_detector.cube_color_palette
    pal_labs = {}
    for cname, face_ch in COLOR_NAME_TO_FACE.items():
        if cname in pal:
            pal_labs[face_ch] = bgr2lab(pal[cname])
    if len(pal_labs) != 6:
        return None

    non_center_slots = [idx for idx in range(54) if idx % 9 != 4]
    cost_48x6 = np.zeros((48, 6), dtype=np.float64)
    cost_48x48 = np.zeros((48, 48), dtype=np.float64)
    col_labels = []
    for f in FACE_ORDER:
        col_labels.extend([f] * 8)

    for r, slot in enumerate(non_center_slots):
        lab_s = labs[slot]
        for c_idx, f in enumerate(FACE_ORDER):
            d = ciede2000(lab_s, pal_labs[f])
            cost_48x6[r, c_idx] = d
            cost_48x48[r, c_idx * 8:(c_idx + 1) * 8] = d

    row_ind, col_ind = linear_sum_assignment(cost_48x48)
    arr = ['?'] * 54
    for fi, f in enumerate(FACE_ORDER):
        arr[fi * 9 + 4] = f
    total_de = 0.0
    for r, c in zip(row_ind, col_ind):
        slot = non_center_slots[r]
        arr[slot] = col_labels[c]
        total_de += float(cost_48x48[r, c])

    return {
        'ok': True,
        'state': ''.join(arr),
        'global_total_de': round(total_de, 2),
        'corrections': [],
        'correction_count': 0,
        'cost_48x6': cost_48x6,
        'non_center_slots': non_center_slots,
        'model_name': 'saved_palette',
    }


def _enumerate_single_swaps(state_arr, cost_48x6, non_center_slots, max_de=38.0):
    """Return all valid color-preserving 2-sticker swaps sorted by ascending extra dE."""
    swaps = []
    n = len(non_center_slots)
    cur_c = [FACE_TO_IDX[state_arr[slot]] for slot in non_center_slots]
    cur_cost = [cost_48x6[r, cur_c[r]] for r in range(n)]

    for i in range(n):
        ci = cur_c[i]
        for j in range(i + 1, n):
            cj = cur_c[j]
            if ci == cj:
                continue
            delta = (cost_48x6[i, cj] + cost_48x6[j, ci]) - (cur_cost[i] + cur_cost[j])
            if delta <= max_de:
                swaps.append((float(delta), i, j))

    swaps.sort(key=lambda item: item[0])
    return swaps


def _enumerate_3_cycles(state_arr, cost_48x6, non_center_slots, top_k_stickers=14, max_de=42.0):
    """Return low-cost 3-sticker color cycles (a->b->c->a) among the most ambiguous stickers."""
    n = len(non_center_slots)
    cur_c = [FACE_TO_IDX[state_arr[slot]] for slot in non_center_slots]

    # Rank stickers by how close their 2nd-best color is to their assigned color
    margins = []
    for r in range(n):
        c_assigned = cur_c[r]
        assigned_d = cost_48x6[r, c_assigned]
        best_alt = min(cost_48x6[r, c] for c in range(6) if c != c_assigned)
        margins.append((best_alt - assigned_d, r))
    margins.sort(key=lambda x: x[0])
    ambig = [r for _, r in margins[:top_k_stickers]]

    cycles = []
    m = len(ambig)
    for a_idx in range(m):
        i = ambig[a_idx]
        ci = cur_c[i]
        for b_idx in range(a_idx + 1, m):
            j = ambig[b_idx]
            cj = cur_c[j]
            if cj == ci:
                continue
            for c_idx in range(b_idx + 1, m):
                k = ambig[c_idx]
                ck = cur_c[k]
                if ck == ci or ck == cj:
                    continue
                base = cost_48x6[i, ci] + cost_48x6[j, cj] + cost_48x6[k, ck]
                # Direction 1: i<-cj, j<-ck, k<-ci
                d1 = (cost_48x6[i, cj] + cost_48x6[j, ck] + cost_48x6[k, ci]) - base
                if d1 <= max_de:
                    cycles.append((float(d1), i, j, k, 1))
                # Direction 2: i<-ck, j<-ci, k<-cj
                d2 = (cost_48x6[i, ck] + cost_48x6[j, ci] + cost_48x6[k, cj]) - base
                if d2 <= max_de:
                    cycles.append((float(d2), i, j, k, 2))

    cycles.sort(key=lambda item: item[0])
    return cycles


def _find_suspect_face(cost_48x6, non_center_slots, state_arr):
    """Identify which face has the highest total color ambiguity (to guide user if >4 errors)."""
    face_ambiguity = {f: 0.0 for f in FACE_ORDER}
    for r, slot in enumerate(non_center_slots):
        face_key = FACE_ORDER[slot // 9]
        c_assigned = FACE_TO_IDX[state_arr[slot]]
        d_self = float(cost_48x6[r, c_assigned])
        d_alt = float(min(cost_48x6[r, c] for c in range(6) if c != c_assigned))
        # High self-distance or near-zero margin means noisy/glared/occluded sticker
        uncertainty = max(0.0, d_self - 6.0) + max(0.0, 12.0 - (d_alt - d_self))
        face_ambiguity[face_key] += uncertainty
    worst_face = max(face_ambiguity.items(), key=lambda kv: kv[1])[0]
    return worst_face, {k: round(v, 1) for k, v in face_ambiguity.items()}


def solve_cube_joint_map(raw_bgr_by_face, time_budget_s=0.45):
    """
    Joint Self-Calibrating Color-Swap + 4^6 Orientation MAP Solver.

    Automatically tries:
      1. Top-1 Hungarian across 3 color models (self-raw, self-WB, saved-palette) x 4^6 CSP
      2. Best-first Joint ECC Color Perturbations (1-swap, 3-cycle, 2-swap) x 4^6 CSP
         up to `time_budget_s` seconds, finding the lowest-cost physically valid cube!
    """
    t0 = time.perf_counter()

    res_chroma = solve_global_colors(raw_bgr_by_face, use_white_balance=False, chroma_robust=True)
    if not res_chroma.get('ok'):
        return res_chroma
    res_chroma['model_name'] = 'self_chroma'

    res_raw = solve_global_colors(raw_bgr_by_face, use_white_balance=False, chroma_robust=False)
    res_raw['model_name'] = 'self_raw'

    res_wb = solve_global_colors(raw_bgr_by_face, use_white_balance=True, chroma_robust=False)
    if res_wb.get('ok'):
        res_wb['model_name'] = 'self_wb'

    res_pal = _solve_saved_palette_model(raw_bgr_by_face)

    # Prioritize live-session self-calibrated models (lighting-matched!), with saved palette as fallback
    primary_models = [m for m in (res_chroma, res_raw, res_wb) if m and m.get('ok')]
    all_models = list(primary_models) + ([res_pal] if res_pal and res_pal.get('ok') else [])

    # Phase 1: Check Top-1 coloring of all models (typically ~15ms total)
    direct_hits = []
    seen_states = set()
    for priority_idx, m in enumerate(all_models):
        st = m['state']
        if st in seen_states:
            continue
        seen_states.add(st)
        align = solve_face_orientations(st)
        if align.get('ok'):
            # Prefer self-calibrated models over stale saved palette
            rank_score = (0 if priority_idx < len(primary_models) else 1000.0) + m['global_total_de']
            direct_hits.append((rank_score, m, align))

    if direct_hits:
        direct_hits.sort(key=lambda x: x[0])
        _, chosen, align = direct_hits[0]
        return _format_result(
            chosen, align,
            ecc_swaps=[],
            ecc_tested=len(seen_states),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Phase 2: Joint Color-Swap + 4^6 Orientation Error-Correcting Search!
    # Search live self-calibrated models first (ranked by true extra dE), fallback to saved palette
    def _search_models(model_list, deadline):
        candidates = []
        for m in model_list:
            st_arr = list(m['state'])
            c_mat = m['cost_48x6']
            slots = m['non_center_slots']

            # 2a. Single swaps (fixes 2 stickers)
            swaps = _enumerate_single_swaps(st_arr, c_mat, slots, max_de=40.0)
            for delta, i, j in swaps[:120]:
                arr = list(st_arr)
                si, sj = slots[i], slots[j]
                arr[si], arr[sj] = arr[sj], arr[si]
                cand = ''.join(arr)
                if cand not in seen_states:
                    seen_states.add(cand)
                    desc = [_swap_desc(si, st_arr[si], arr[si]), _swap_desc(sj, st_arr[sj], arr[sj])]
                    candidates.append((delta, '1-swap', m, cand, desc))

            # 2b. 3-cycles (fixes 3 stickers)
            cycles = _enumerate_3_cycles(st_arr, c_mat, slots, top_k_stickers=14, max_de=45.0)
            for delta, i, j, k, direction in cycles[:80]:
                arr = list(st_arr)
                si, sj, sk = slots[i], slots[j], slots[k]
                if direction == 1:
                    arr[si], arr[sj], arr[sk] = st_arr[sj], st_arr[sk], st_arr[si]
                else:
                    arr[si], arr[sj], arr[sk] = st_arr[sk], st_arr[si], st_arr[sj]
                cand = ''.join(arr)
                if cand not in seen_states:
                    seen_states.add(cand)
                    desc = [
                        _swap_desc(si, st_arr[si], arr[si]),
                        _swap_desc(sj, st_arr[sj], arr[sj]),
                        _swap_desc(sk, st_arr[sk], arr[sk]),
                    ]
                    candidates.append((delta + 0.5, '3-cycle', m, cand, desc))

            # 2c. Disjoint Double Swaps (fixes 4 stickers — e.g. 2 orange<->red pairs!)
            top_swaps = swaps[:28]
            double_list = []
            for a in range(len(top_swaps)):
                d1, i1, j1 = top_swaps[a]
                for b in range(a + 1, len(top_swaps)):
                    d2, i2, j2 = top_swaps[b]
                    if i1 == i2 or i1 == j2 or j1 == i2 or j1 == j2:
                        continue
                    if d1 + d2 <= 55.0:
                        double_list.append((d1 + d2, i1, j1, i2, j2))
            double_list.sort(key=lambda x: x[0])
            for delta, i1, j1, i2, j2 in double_list[:260]:
                arr = list(st_arr)
                s1, s2, s3, s4 = slots[i1], slots[j1], slots[i2], slots[j2]
                arr[s1], arr[s2] = arr[s2], arr[s1]
                arr[s3], arr[s4] = arr[s4], arr[s3]
                cand = ''.join(arr)
                if cand not in seen_states:
                    seen_states.add(cand)
                    desc = [
                        _swap_desc(s1, st_arr[s1], arr[s1]),
                        _swap_desc(s2, st_arr[s2], arr[s2]),
                        _swap_desc(s3, st_arr[s3], arr[s3]),
                        _swap_desc(s4, st_arr[s4], arr[s4]),
                    ]
                    candidates.append((delta + 1.0, '2-swap', m, cand, desc))

        candidates.sort(key=lambda x: x[0])
        tested_local = 0
        for delta, kind, m, cand_state, swap_descs in candidates:
            if time.perf_counter() > deadline:
                break
            tested_local += 1
            align = solve_face_orientations(cand_state)
            if align.get('ok'):
                return _format_result(
                    m, align,
                    ecc_swaps=swap_descs,
                    ecc_kind=kind,
                    ecc_delta_de=round(delta, 2),
                    ecc_tested=tested_local,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                ), tested_local
        return None, tested_local

    hit, tested_p = _search_models(primary_models, t0 + time_budget_s * 0.80)
    if hit is not None:
        return hit

    tested = len(all_models) + tested_p
    if res_pal and res_pal.get('ok') and time.perf_counter() < t0 + time_budget_s:
        hit_pal, tested_pal = _search_models([res_pal], t0 + time_budget_s)
        tested += tested_pal
        if hit_pal is not None:
            return hit_pal

    # Phase 3: Still unsolvable (>4 errors, likely 1 severely blurred/occluded face) -> pinpoint suspect face!
    suspect_face, ambig_map = _find_suspect_face(
        res_raw['cost_48x6'], res_raw['non_center_slots'], list(res_raw['state'])
    )
    out = _strip_internal(res_raw)
    out['used_white_balance'] = False
    out['orientation_alignment'] = {
        'ok': False,
        'error': f'色差不确定度最高的是【{COLOR_NAME_ZH[suspect_face]}面 ({suspect_face})】，请把该面重新对准镜头停半秒即可自动覆盖求解！',
        'suspect_face': suspect_face,
        'face_ambiguity': ambig_map,
    }
    out['ecc_rescued'] = False
    out['ecc_tested'] = tested
    out['suspect_face'] = suspect_face
    out['elapsed_ms'] = round((time.perf_counter() - t0) * 1000.0, 1)
    return out


def _swap_desc(slot, old_f, new_f):
    face_key = FACE_ORDER[slot // 9]
    cell_idx = slot % 9
    return {
        'slot': slot,
        'face': face_key,
        'cell': cell_idx,
        'from': old_f,
        'to': new_f,
        'desc': f'{face_key}面第{cell_idx + 1}格：{COLOR_NAME_ZH[old_f]} → {COLOR_NAME_ZH[new_f]}',
    }


def _strip_internal(m):
    return {k: v for k, v in m.items() if k not in ('cost_48x6', 'non_center_slots')}


def _format_result(model_res, align, ecc_swaps=None, ecc_kind=None, ecc_delta_de=0.0, ecc_tested=1, elapsed_ms=0.0):
    out = _strip_internal(model_res)
    out['used_white_balance'] = (model_res.get('model_name') == 'self_wb')
    out['color_model'] = model_res.get('model_name', 'self_raw')
    out['state'] = align['state']
    out['orientation_alignment'] = align
    out['ecc_rescued'] = bool(ecc_swaps)
    out['ecc_kind'] = ecc_kind
    out['ecc_delta_de'] = ecc_delta_de
    out['ecc_tested'] = ecc_tested
    out['elapsed_ms'] = round(elapsed_ms, 1)
    if ecc_swaps:
        existing = list(out.get('corrections', []))
        existing.extend(ecc_swaps)
        out['corrections'] = existing
        out['correction_count'] = len(existing)
    return out
