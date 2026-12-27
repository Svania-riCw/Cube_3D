#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pretrained Visual Backbone (ConvNeXt-Tiny) + Multi-Scale 3x3 RoIAlign Dual-Head Network
for Rubik's Cube Sticker Color Classification & Validity Verification.

Architecture:
  - Input: 224x224 Homography-rectified cube face (BGR -> RGB, ImageNet normalized)
  - Backbone: ConvNeXt-Tiny (ImageNet-1K pretrained)
      * Stage 3 feature map: [B, 384, 14, 14] (high spatial resolution for 3x3 cells)
      * Stage 4 feature map: [B, 768,  7,  7] (strong lighting/color-constancy semantics)
  - 3x3 Inset RoIAlign (`torchvision.ops.roi_align`):
      * Extracts 9 sticker Regions of Interest inset by 12% inside each 1/3 cell
        so pooling focuses strictly on sticker interiors, avoiding dark inter-sticker seams.
      * Concatenates [Stage3_RoI (384), Stage4_RoI (768), Global_Context (768)] -> 1920-d per cell.
        (Global context acts as implicit neural white-balance across the whole face!)
  - Dual Heads:
      * Color Head: [B, 9, 6] logits for canonical classes ['U','R','F','D','L','B']
      * Valid Head: [B] binary logit (real cube face vs human face / glasses / clutter / occlusion)
"""

import os
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.ops import roi_align

from cube_model import COLOR_NAME_ZH, FACE_ORDER
from joint_cube_solver import (
    _enumerate_3_cycles,
    _enumerate_single_swaps,
    _find_suspect_face,
    _swap_desc,
)
from helpers import bgr2lab
from neural_tta import GroupTheoryTTA, compute_sticker_uncertainty
from orientation_solver import solve_face_orientations

FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}
FACE_TO_COLOR = {
    'U': 'white',
    'R': 'red',
    'F': 'green',
    'D': 'yellow',
    'L': 'orange',
    'B': 'blue',
}

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

DEFAULT_ROI_WEIGHTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'models', 'cube_color_roi_best.pt')
)


def build_3x3_roi_boxes(img_size=IMG_SIZE, inset_frac=0.12):
    """
    Build the 9 normalized-to-pixel [x1, y1, x2, y2] RoI boxes for a 3x3 face grid.
    Each cell spans 1/3 of the rectified face; inset_frac=0.12 crops away black plastic seams.
    """
    cell = float(img_size) / 3.0
    pad = cell * inset_frac
    boxes = []
    for r in range(3):
        for c in range(3):
            x1 = c * cell + pad
            y1 = r * cell + pad
            x2 = (c + 1) * cell - pad
            y2 = (r + 1) * cell - pad
            boxes.append([x1, y1, x2, y2])
    return torch.tensor(boxes, dtype=torch.float32)  # [9, 4]


class CubeFaceRoINet(nn.Module):
    """ConvNeXt-Tiny + Multi-Scale 3x3 RoIAlign + Global-Context Dual-Head Network."""

    def __init__(self, pretrained=True, inset_frac=0.12, dropout=0.2):
        super().__init__()
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = tv_models.convnext_tiny(weights=weights)
        # ConvNeXt features Sequential layout:
        #   0: stem (stride 4, 96)
        #   1: stage1 (96)
        #   2-3: downsample + stage2 (stride 8, 192)
        #   4-5: downsample + stage3 (stride 16, 384 -> 14x14)
        #   6-7: downsample + stage4 (stride 32, 768 -> 7x7)
        self.stem_to_stage3 = nn.Sequential(*list(backbone.features[:6]))
        self.stage4 = nn.Sequential(*list(backbone.features[6:]))

        self.register_buffer('base_rois', build_3x3_roi_boxes(IMG_SIZE, inset_frac), persistent=False)

        # Per-cell feature dim: stage3 (384) + stage4 (768) + global_context (768) = 1920
        cell_dim = 384 + 768 + 768
        self.color_head = nn.Sequential(
            nn.LayerNorm(cell_dim),
            nn.Linear(cell_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 6),
        )

        # Global face validity head (real 3x3 cube vs human face / glasses / clutter / occlusion)
        self.valid_head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _batch_rois(self, batch_size, device, dtype):
        # Format required by torchvision.ops.roi_align: [N_rois, 5] -> (batch_idx, x1, y1, x2, y2)
        b_idx = torch.arange(batch_size, device=device, dtype=dtype).repeat_interleave(9).unsqueeze(1)
        boxes = self.base_rois.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 4)
        return torch.cat([b_idx, boxes], dim=1)

    def forward(self, x, return_embeds=False):
        B = x.shape[0]
        f3 = self.stem_to_stage3(x)  # [B, 384, 14, 14]
        f4 = self.stage4(f3)         # [B, 768,  7,  7]

        rois = self._batch_rois(B, x.device, f3.dtype)

        # Multi-scale 3x3 RoIAlign: spatial_scale = feature_map_size / IMG_SIZE
        r3 = roi_align(f3, rois, output_size=(2, 2), spatial_scale=f3.shape[-1] / float(IMG_SIZE), aligned=True)
        r3 = r3.mean(dim=(-2, -1)).view(B, 9, 384)

        r4 = roi_align(f4, rois, output_size=(1, 1), spatial_scale=f4.shape[-1] / float(IMG_SIZE), aligned=True)
        r4 = r4.view(B, 9, 768)

        # Global face context vector (implicit neural white-balance & lighting cue)
        g4 = f4.mean(dim=(-2, -1))                       # [B, 768]
        g4_exp = g4.unsqueeze(1).expand(B, 9, 768)       # [B, 9, 768]

        cell_feat = torch.cat([r3, r4, g4_exp], dim=-1)  # [B, 9, 1920]
        # Penultimate 256-d embedding before final Linear(256, 6) for Group-Theory TTA
        embeds = self.color_head[:-1](cell_feat)         # [B, 9, 256]
        color_logits = self.color_head[-1](embeds)       # [B, 9, 6]
        valid_logit = self.valid_head(g4).squeeze(-1)    # [B]
        if return_embeds:
            return color_logits, valid_logit, embeds
        return color_logits, valid_logit


def preprocess_warped_bgr(warped_bgr):
    """Convert a 240x240 (or any square) BGR numpy image to normalized [3, 224, 224] float32 tensor."""
    if warped_bgr.shape[0] != IMG_SIZE or warped_bgr.shape[1] != IMG_SIZE:
        img = cv2.resize(warped_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    else:
        img = warped_bgr
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(chw)


def _extract_cell_lab_features(warped_bgr):
    """Extract glare-trimmed normalized CIE Lab features [9, 3] for Neuro-Photometric TTA."""
    h, w = warped_bgr.shape[:2]
    sh, sw = h // 3, w // 3
    mh, mw = int(sh * 0.24), int(sw * 0.24)
    feats = np.zeros((9, 3), dtype=np.float32)
    for idx in range(9):
        r, c = divmod(idx, 3)
        roi = warped_bgr[r * sh + mh:(r + 1) * sh - mh, c * sw + mw:(c + 1) * sw - mw]
        px = roi.reshape(-1, 3).astype(np.float32)
        if len(px) >= 16:
            luma = px.mean(axis=1)
            lo, hi = np.percentile(luma, 10), np.percentile(luma, 85)
            mid = px[(luma >= lo) & (luma <= hi)]
            bgr = mid.mean(axis=0) if len(mid) > 0 else px.mean(axis=0)
        else:
            bgr = px.mean(axis=0)
        L, a, b = bgr2lab((float(bgr[0]), float(bgr[1]), float(bgr[2])))
        # Normalized perceptual Lab coordinates weighted to preserve chromaticity (a*, b*)
        feats[idx] = [L / 100.0, a / 65.0, b / 65.0]
    return feats


class NeuralColorClassifier:
    """Fast GPU/CPU inference wrapper for CubeFaceRoINet with built-in Neuro-Photometric Group-Theory TTA."""

    def __init__(self, weights_path=DEFAULT_ROI_WEIGHTS, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = CubeFaceRoINet(pretrained=False).to(self.device)
        ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.use_amp = (self.device.type == 'cuda')
        # 256-d ConvNeXt RoI embedding + 3-d live CIE Lab = 259-d Neuro-Photometric feature
        self.tta = GroupTheoryTTA(embed_dim=259)

    @torch.no_grad()
    def predict_batch(self, warped_bgr_list, use_tta=True):
        if not warped_bgr_list:
            return []
        batch = torch.stack([preprocess_warped_bgr(im) for im in warped_bgr_list], dim=0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            color_logits, valid_logits, embeds = self.model(batch, return_embeds=True)
        base_logits_np = color_logits.float().cpu().numpy()
        embeds_np = embeds.float().cpu().numpy()
        valid_probs = torch.sigmoid(valid_logits.float()).cpu().numpy()

        out = []
        for i, raw_im in enumerate(warped_bgr_list):
            # Fuse L2-normalized 256-d deep RoI feature with uncollapsed 3-d live CIE Lab!
            e_deep = embeds_np[i]
            e_deep = e_deep / np.maximum(np.linalg.norm(e_deep, axis=-1, keepdims=True), 1e-6)
            lab_feat = _extract_cell_lab_features(raw_im)
            # Keep deep semantics (norm=1) + strong uncollapsed perceptual Lab chromaticity (a*, b*, L*)
            hybrid_emb = np.concatenate([e_deep * 0.5, lab_feat * 2.5], axis=-1).astype(np.float32)  # [9, 259]

            lg = (
                self.tta.adapt_logits(base_logits_np[i], hybrid_emb)
                if (use_tta and self.tta.active)
                else base_logits_np[i]
            )
            lg_t = torch.from_numpy(lg)
            lp = F.log_softmax(lg_t, dim=-1).numpy()
            pr = F.softmax(lg_t, dim=-1).numpy()
            pred_ids = np.argmax(lg, axis=-1)
            face_chars = [FACE_ORDER[int(c)] for c in pred_ids]
            ent, margin = compute_sticker_uncertainty(lg)
            out.append({
                'valid_prob': float(valid_probs[i]),
                'logits_9x6': lg,
                'base_logits_9x6': base_logits_np[i],
                'embeds_9x256': hybrid_emb,
                'log_probs_9x6': lp,
                'probs_9x6': pr,
                'entropy_9': ent,
                'margin_9': margin,
                'faces_9': face_chars,
                'colors_9': [FACE_TO_COLOR[f] for f in face_chars],
            })
        return out

    def predict_one(self, warped_bgr, use_tta=True):
        return self.predict_batch([warped_bgr], use_tta=use_tta)[0]


def solve_neural_joint_map(log_probs_by_face, temperature=1.0, time_budget_s=0.45):
    """
    Seamless integration with Cube 3D's 6x9 Hungarian + 4^6 Orientation CSP + Group-Theory ECC!
    Takes per-face neural log-probabilities {'U': [9, 6], ..., 'B': [9, 6]} (or raw logits),
    converts to a 48x6 Negative Log-Likelihood (NLL) cost matrix, solves 6x9 Hungarian,
    and runs Best-First Group-Theory ECC (1-swap / 3-cycle / 2-swap) x 4^6 Orientation CSP!
    """
    t0 = time.perf_counter()
    missing = [f for f in FACE_ORDER if f not in log_probs_by_face]
    if missing:
        return {'ok': False, 'error': f'缺少面概率数据: {missing}'}

    non_center_slots = [idx for idx in range(54) if idx % 9 != 4]
    cost_48x6 = np.zeros((48, 6), dtype=np.float64)
    cost_48x48 = np.zeros((48, 48), dtype=np.float64)
    col_labels = []
    for f in FACE_ORDER:
        col_labels.extend([f] * 8)

    r_idx = 0
    for fi, f in enumerate(FACE_ORDER):
        lp = np.asarray(log_probs_by_face[f], dtype=np.float64)
        # Re-normalize as log_softmax in case raw logits were passed
        scaled = lp / max(1e-3, float(temperature))
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        lsm = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        nll = -lsm  # lower is better (exact negative log-likelihood!)
        for cell in range(9):
            if cell == 4:
                continue
            cost_48x6[r_idx, :] = nll[cell, :]
            for c_idx in range(6):
                cost_48x48[r_idx, c_idx * 8:(c_idx + 1) * 8] = nll[cell, c_idx]
            r_idx += 1

    # Top-1 6x9 Hungarian optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_48x48)
    arr = ['?'] * 54
    for fi, f in enumerate(FACE_ORDER):
        arr[fi * 9 + 4] = f
    total_nll = 0.0
    for r, c in zip(row_ind, col_ind):
        arr[non_center_slots[r]] = col_labels[c]
        total_nll += float(cost_48x48[r, c])

    top1_state = ''.join(arr)

    # Also compute per-sticker uncertainty (normalized Shannon entropy) in pre-rotation order
    ent_by_face = {}
    for f in FACE_ORDER:
        ent9, _ = compute_sticker_uncertainty(log_probs_by_face[f], temperature=temperature)
        ent_by_face[f] = [round(float(v), 3) for v in ent9]

    def _aligned_uncertainty(rotations):
        from cube_topology import rotate_grid_3x3
        out54 = []
        for f in FACE_ORDER:
            rk = int((rotations or {}).get(f, 0)) % 4
            out54.extend(rotate_grid_3x3(ent_by_face[f], rk))
        return out54

    def _map_slots_after_rot(slot_list, rotations):
        from cube_topology import rotate_grid_3x3
        mapped = []
        for slot in slot_list:
            fi, cell = divmod(slot, 9)
            f = FACE_ORDER[fi]
            rk = int((rotations or {}).get(f, 0)) % 4
            perm = rotate_grid_3x3(list(range(9)), rk)
            new_cell = perm.index(cell)
            mapped.append(fi * 9 + new_cell)
        return sorted(set(mapped))

    # Phase 1: Check Top-1 Hungarian directly against 4^6 Orientation CSP
    align = solve_face_orientations(top1_state)
    if align.get('ok'):
        return {
            'ok': True,
            'state': align['state'],
            'top1_state': top1_state,
            'orientation_alignment': align,
            'total_nll': round(total_nll, 3),
            'ecc_rescued': False,
            'ecc_kind': None,
            'ecc_rescued_slots': [],
            'uncertainty_54': _aligned_uncertainty(align.get('rotations')),
            'ecc_tested': 1,
            'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # Phase 2: Best-First NLL-Ordered Joint ECC (1-swap, 3-cycle, 2-swap) x 4^6 CSP
    seen = {top1_state}
    st_arr = list(top1_state)
    candidates = []

    swaps = _enumerate_single_swaps(st_arr, cost_48x6, non_center_slots, max_de=18.0)
    for delta, i, j in swaps[:120]:
        a = list(st_arr)
        si, sj = non_center_slots[i], non_center_slots[j]
        a[si], a[sj] = a[sj], a[si]
        cand = ''.join(a)
        if cand not in seen:
            seen.add(cand)
            candidates.append((delta, '1-swap', cand, [_swap_desc(si, st_arr[si], a[si]), _swap_desc(sj, st_arr[sj], a[sj])]))

    cycles = _enumerate_3_cycles(st_arr, cost_48x6, non_center_slots, top_k_stickers=14, max_de=22.0)
    for delta, i, j, k, direction in cycles[:80]:
        a = list(st_arr)
        si, sj, sk = non_center_slots[i], non_center_slots[j], non_center_slots[k]
        if direction == 1:
            a[si], a[sj], a[sk] = st_arr[sj], st_arr[sk], st_arr[si]
        else:
            a[si], a[sj], a[sk] = st_arr[sk], st_arr[si], st_arr[sj]
        cand = ''.join(a)
        if cand not in seen:
            seen.add(cand)
            candidates.append((delta + 0.2, '3-cycle', cand, []))

    top_swaps = swaps[:26]
    double_list = []
    for a_i in range(len(top_swaps)):
        d1, i1, j1 = top_swaps[a_i]
        for b_i in range(a_i + 1, len(top_swaps)):
            d2, i2, j2 = top_swaps[b_i]
            if i1 in (i2, j2) or j1 in (i2, j2):
                continue
            if d1 + d2 <= 26.0:
                double_list.append((d1 + d2, i1, j1, i2, j2))
    double_list.sort(key=lambda x: x[0])
    for delta, i1, j1, i2, j2 in double_list[:220]:
        a = list(st_arr)
        s1, s2, s3, s4 = non_center_slots[i1], non_center_slots[j1], non_center_slots[i2], non_center_slots[j2]
        a[s1], a[s2] = a[s2], a[s1]
        a[s3], a[s4] = a[s4], a[s3]
        cand = ''.join(a)
        if cand not in seen:
            seen.add(cand)
            candidates.append((delta + 0.4, '2-swap', cand, []))

    candidates.sort(key=lambda x: x[0])
    deadline = t0 + time_budget_s
    tested = 1
    for delta, kind, cand_state, descs in candidates:
        if time.perf_counter() > deadline:
            break
        tested += 1
        al = solve_face_orientations(cand_state)
        if al.get('ok'):
            raw_changed = [idx for idx in range(54) if cand_state[idx] != top1_state[idx]]
            return {
                'ok': True,
                'state': al['state'],
                'top1_state': top1_state,
                'orientation_alignment': al,
                'total_nll': round(total_nll + delta, 3),
                'ecc_rescued': True,
                'ecc_kind': kind,
                'ecc_rescued_slots': _map_slots_after_rot(raw_changed, al.get('rotations')),
                'uncertainty_54': _aligned_uncertainty(al.get('rotations')),
                'ecc_tested': tested,
                'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 1),
            }

    suspect_face, ambig_map = _find_suspect_face(cost_48x6, non_center_slots, st_arr)
    return {
        'ok': True,
        'state': top1_state,
        'orientation_alignment': {'ok': False, 'suspect_face': suspect_face, 'face_ambiguity': ambig_map},
        'ecc_rescued': False,
        'ecc_tested': tested,
        'suspect_face': suspect_face,
        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 1),
    }
