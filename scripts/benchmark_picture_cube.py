#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive 50-Scramble Ablation Benchmark for Blind 3D Picture Rubik's Cube.

Evaluates 6 methods across 2 disjoint test cube sets ('art' masterpieces & 'photo'
real-world photography) and 3 physical difficulty regimes:
  1. Ideal Flush Seams       (bezel=0px, no lighting jitter)
  2. Physical Bezel Gap      (bezel=6px/side -> 12px missing across every seam!)
  3. Hard Bezel + Lighting   (bezel=6px/side + per-face exposure/tint jitter!)

Methods compared:
  - L2 (No ECC)
  - MGC (No ECC)
  - MGC + Supercube ECC
  - MGC + ConvNeXt Semantic + Supercube ECC
  - DeepSeamNet + ConvNeXt Semantic + Supercube ECC
  - Hybrid (MGC + DeepSeamNet + ConvNeXt Semantic) + Supercube ECC

Outputs both JSON summary and Markdown report + visual before/after collage!
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Dict, List

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from cube_model import FACE_ORDER
from picture_cube_solver import (
    blind_solve_picture_cube,
    evaluate_prediction,
    load_face_set,
)
from supercube_model import generate_supercube_scramble, render_supercube_patches


def apply_face_lighting_jitter(patches: List[np.ndarray], rng: random.Random) -> List[np.ndarray]:
    """
    Simulate 6 different faces being photographed/viewed under slightly different
    exposures & color temperatures when scrambled (so adjacent pieces on a solved
    face came from differently lit faces of the scrambled cube!).
    """
    face_gains = [rng.uniform(0.84, 1.16) for _ in range(6)]
    face_bias = [rng.uniform(-14.0, 14.0) for _ in range(6)]
    face_tint = [
        np.array([rng.uniform(0.93, 1.07) for _ in range(3)], dtype=np.float32)
        for _ in range(6)
    ]
    out: List[np.ndarray] = []
    for slot, p in enumerate(patches):
        f = slot // 9
        arr = p.astype(np.float32) * face_gains[f] * face_tint[f] + face_bias[f]
        out.append(np.clip(arr, 0, 255).astype(np.uint8))
    return out


def save_demo_collage(
    faces: Dict[str, np.ndarray],
    patches_scrambled: List[np.ndarray],
    reconstructed_faces: Dict[str, np.ndarray],
    out_path: str,
):
    """Save a crisp visual demo showing Scrambled 6 Faces -> Blindly Reconstructed 6 Faces."""
    ts = 72
    gap = 8
    pad = 16
    # Build 2x3 grid for scrambled and 2x3 grid for reconstructed side-by-side
    def make_grid(face_imgs: Dict[str, np.ndarray], title: str) -> np.ndarray:
        fw = ts * 3
        grid_h = fw * 2 + gap + 34
        grid_w = fw * 3 + gap * 2
        canvas = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)
        cv2.putText(canvas, title, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 245, 255), 2, cv2.LINE_AA)
        for idx, f in enumerate(FACE_ORDER):
            r, c = idx // 3, idx % 3
            y0 = 34 + r * (fw + gap)
            x0 = c * (fw + gap)
            im = cv2.resize(face_imgs[f], (fw, fw), interpolation=cv2.INTER_AREA)
            canvas[y0:y0 + fw, x0:x0 + fw] = im
            cv2.rectangle(canvas, (x0, y0), (x0 + fw - 1, y0 + fw - 1), (80, 90, 110), 1)
            cv2.putText(canvas, f, (x0 + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        return canvas

    scr_faces: Dict[str, np.ndarray] = {}
    for fi, f in enumerate(FACE_ORDER):
        c = np.zeros((ts * 3, ts * 3, 3), dtype=np.uint8)
        for cell in range(9):
            r, col = cell // 3, cell % 3
            p = cv2.resize(patches_scrambled[fi * 9 + cell], (ts, ts), interpolation=cv2.INTER_AREA)
            c[r * ts:(r + 1) * ts, col * ts:(col + 1) * ts] = p
        scr_faces[f] = c

    left_g = make_grid(scr_faces, 'Input: Scrambled 54 Patches (Zero Reference)')
    right_g = make_grid(reconstructed_faces, 'Output: Blindly Inferred 6 Solved Faces')
    sep = np.full((left_g.shape[0], 28, 3), 24, dtype=np.uint8)
    full = np.hstack([left_g, sep, right_g])
    full_pad = cv2.copyMakeBorder(full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.imwrite(out_path, cv2.cvtColor(full_pad, cv2.COLOR_RGB2BGR))


def main():
    n_scrambles = 25  # 25 per set x 2 sets = 50 total scrambles per regime!
    sets = {
        'art': load_face_set(os.path.join(ROOT, 'web', 'assets', 'picture_cube', 'art'), size=288),
        'photo': load_face_set(os.path.join(ROOT, 'web', 'assets', 'picture_cube', 'photo'), size=288),
    }

    regimes = [
        ('flush_0px', 0, False, 'Ideal Flush (bezel=0px)'),
        ('bezel_6px', 6, False, 'Physical Bezel (bezel=6px/side, 12px gap)'),
        ('bezel_6px_light', 6, True, 'Hard Bezel + Per-Face Lighting Shift'),
    ]

    methods = [
        ('l2_no_ecc', 'l2', False, 'Lab Border L2 (No ECC)'),
        ('mgc_no_ecc', 'mgc', False, 'Classic MGC (No ECC)'),
        ('mgc_ecc', 'mgc', True, 'Classic MGC + Supercube ECC'),
        ('mgc_sem_ecc', 'mgc_semantic', True, 'Classic MGC + ConvNeXt Semantic + ECC'),
        ('deep_sem_ecc', 'deep_semantic', True, 'DeepSeamNet + Semantic + ECC'),
        ('li_mgc_sem_ecc', 'li_mgc_semantic', True, 'LI-MGC (Lighting-Invariant) + Semantic + ECC'),
        ('hybrid_ecc', 'li_mgc_deep_semantic', True, 'Hybrid (LI-MGC + DeepSeam + Semantic) + ECC'),
    ]

    # Pre-generate 25 deterministic scrambles per set (50 total)
    rng = random.Random(2026)
    scrambles = []
    for set_name in ('art', 'photo'):
        for i in range(n_scrambles):
            gt, scr_moves = generate_supercube_scramble(20, rng=rng)
            scrambles.append((set_name, i, gt, scr_moves))

    # Warm up models once
    warm_p = render_supercube_patches(sets['art'], scrambles[0][2], tile_size=96, bezel_px=0)
    _ = blind_solve_picture_cube(warm_p, mode='mgc_deep_semantic', use_ecc=True)

    summary = {}
    demo_saved = False

    for reg_key, bezel_px, use_light, reg_label in regimes:
        print(f'\n=== Regime: {reg_label} (50 scrambles: 25 Art + 25 Photo) ===')
        summary[reg_key] = {'label': reg_label, 'methods': {}}

        # Pre-render the 50 scrambled patch lists for this regime identically across all methods
        rendered_trials = []
        reg_rng = random.Random(777 + bezel_px * 13 + (1000 if use_light else 0))
        for set_name, i, gt, scr_moves in scrambles:
            patches = render_supercube_patches(sets[set_name], gt, tile_size=96, bezel_px=bezel_px)
            if use_light:
                patches = apply_face_lighting_jitter(patches, reg_rng)
            rendered_trials.append((set_name, i, gt, patches))

        for m_key, mode, use_ecc, m_label in methods:
            exact54 = 0
            center6 = 0
            solvable = 0
            ecc_triggered = 0
            stickers_sum = 0
            koc_sum = 0
            moves_list = []
            times_ms = []

            for set_name, i, gt, patches in rendered_trials:
                res = blind_solve_picture_cube(patches, mode=mode, use_ecc=use_ecc)
                ev = evaluate_prediction(gt, res['inferred_state'])
                if ev['exact_54']:
                    exact54 += 1
                if ev['center_exact_6']:
                    center6 += 1
                if res['ok']:
                    solvable += 1
                    moves_list.append(res['solve_result']['count'])
                if res['ecc_applied']:
                    ecc_triggered += 1
                stickers_sum += ev['exact_stickers']
                koc_sum += ev['kociemba_matches']
                times_ms.append(res['timings_ms']['total'])

                if not demo_saved and reg_key == 'bezel_6px_light' and m_key == 'hybrid_ecc' and set_name == 'art' and i == 0:
                    save_demo_collage(
                        sets['art'],
                        patches,
                        res['reconstructed_faces'],
                        os.path.join(ROOT, 'reports', 'picture_cube_blind_demo.jpg'),
                    )
                    demo_saved = True

            n = len(rendered_trials)
            row = {
                'label': m_label,
                'exact_54_rate': round(exact54 / n * 100.0, 2),
                'center_6_rate': round(center6 / n * 100.0, 2),
                'sticker_acc': round(stickers_sum / (n * 54) * 100.0, 2),
                'kociemba_acc': round(koc_sum / (n * 54) * 100.0, 2),
                'solvable_rate': round(solvable / n * 100.0, 2),
                'ecc_trigger_rate': round(ecc_triggered / n * 100.0, 2),
                'avg_moves': round(float(np.mean(moves_list)), 1) if moves_list else None,
                'avg_ms': round(float(np.mean(times_ms)), 1),
            }
            summary[reg_key]['methods'][m_key] = row
            print(
                f"  {m_label:42s} | Exact54={row['exact_54_rate']:6.2f}% | "
                f"Center6={row['center_6_rate']:6.2f}% | Sticker={row['sticker_acc']:6.2f}% | "
                f"Solvable={row['solvable_rate']:6.2f}% | {row['avg_ms']:6.1f}ms"
            )

    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    json_path = os.path.join(ROOT, 'reports', 'picture_cube_ablation.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Generate Markdown report
    lines = [
        '# Blind 3D Picture Rubik\'s Cube — 50-Scramble Ablation Report',
        '',
        '- **Test Sets**: 25 random 20-move scrambles on `art` (6 public-domain masterpieces) + 25 on `photo` (6 real-world photos) = **50 trials per regime**.',
        '- **Zero Ground Truth**: Solver receives ONLY the 54 scrambled sticker patches (no target images, no scramble history).',
        '- **Zero Leakage**: `DeepSeamNet` was trained exclusively on 130 disjoint Picsum images (`data/picture_cube_train/`).',
        '',
    ]
    for reg_key, _, _, reg_label in regimes:
        lines.append(f'## {reg_label}')
        lines.append('')
        lines.append('| Method | Exact 54/54 | 6/6 Center Ori | Per-Sticker Acc | Supercube Solvable | Avg Time |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for m_key, _, _, _ in methods:
            r = summary[reg_key]['methods'][m_key]
            lines.append(
                f"| {r['label']} | **{r['exact_54_rate']:.1f}%** | {r['center_6_rate']:.1f}% | "
                f"{r['sticker_acc']:.2f}% | {r['solvable_rate']:.1f}% | {r['avg_ms']:.1f} ms |"
            )
        lines.append('')

    md_path = os.path.join(ROOT, 'reports', 'picture_cube_ablation.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'\nSaved reports to {md_path} and {json_path}')


if __name__ == '__main__':
    main()
