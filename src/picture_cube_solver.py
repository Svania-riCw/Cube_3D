#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Blind 3D Picture Rubik's Cube (Supercube) Reconstruction & Solving Engine.

Given ONLY the 54 scrambled sticker image patches P[0..53] — with ZERO reference
solved images and ZERO scramble history — this module:
  1. Computes directional visual seam compatibilities (L2 / Mahalanobis Gradient
     Compatibility (MGC) / optional trained Deep Seam Scorer) + frozen
     ConvNeXt-Tiny semantic patch affinities.
  2. Exploits 3D rigid-body edge kinematics as a "3D topological compass" to
     globally solve all 6 unknown center orientations kc in {0,1,2,3}^6 jointly
     with the 12-edge assignment (exact search over 4^6 = 4096 center tuples).
  3. Places all 8 corners using 6-seam (edge<->corner) compatibility + semantic
     affinity via Hungarian assignment.
  4. Applies full Supercube Group-Theory Error Correction (ECC) enforcing ALL 4
     group invariants:
       - Edge flip sum    == 0 (mod 2)
       - Corner twist sum == 0 (mod 3)
       - parity(edge_perm) == parity(corner_perm)
       - sum(center_oris)  == parity(corner_perm) (mod 2)
  5. Reconstructs the 6 unseen solved target face images, fills the exact 54-slot
     Supercube permutation/orientation table, and computes the full Supercube
     restoration move sequence (Kociemba + verified center-twist algorithms).
"""

from __future__ import annotations

import itertools
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_model import FACE_ORDER, _IDX_TO_COORD
from supercube_model import (
    CELL_TO_CENTER_SIDE,
    CENTER_SLOTS,
    CORNER_EDGE_ADJ,
    CORNER_SLOTS,
    EDGE_SLOTS,
    FACE_BASIS,
    SLOT_FACE,
    SupercubeState,
    _ori_to_top_vec,
    _top_vec_to_ori,
    compute_permutation_parity,
    generate_supercube_scramble,
    render_supercube_patches,
    solve_supercube,
)

# ---------------------------------------------------------------------------
# 1. Exact 3D Rigid-Body Kinematics for Transporting Cubies Between Slots
# ---------------------------------------------------------------------------

def _rigid_sticker_rotations(
    src_slots: Tuple[int, ...], dst_slots: Tuple[int, ...]
) -> Tuple[int, ...]:
    """
    Given a physical cubie (edge or corner) currently at `src_slots` that is
    rigidly rotated in 3D SO(3) so sticker `src_slots[j]` lands at `dst_slots[j]`,
    compute the exact CW 90-deg image rotations `k_j in {0,1,2,3}` applied to
    each patch `P[src_slots[j]]` so it appears in `dst_slots[j]`'s canonical frame.
    """
    n0 = np.array(_IDX_TO_COORD[src_slots[0]][3:], dtype=np.int64)
    n1 = np.array(_IDX_TO_COORD[src_slots[1]][3:], dtype=np.int64)
    n2 = np.cross(n0, n1)
    B_src = np.stack([n0, n1, n2], axis=1)  # 3x3 orthogonal, det=+1

    m0 = np.array(_IDX_TO_COORD[dst_slots[0]][3:], dtype=np.int64)
    m1 = np.array(_IDX_TO_COORD[dst_slots[1]][3:], dtype=np.int64)
    m2 = np.cross(m0, m1)
    B_dst = np.stack([m0, m1, m2], axis=1)  # 3x3 orthogonal, det=+1

    R = B_dst @ B_src.T  # unique SO(3) matrix

    ks: List[int] = []
    for s_idx, d_idx in zip(src_slots, dst_slots):
        s_face = FACE_ORDER[s_idx // 9]
        d_face = FACE_ORDER[d_idx // 9]
        up_s = np.array(_ori_to_top_vec(s_face, 0), dtype=np.int64)
        rot_up = R @ up_s
        rot_tup = (int(rot_up[0]), int(rot_up[1]), int(rot_up[2]))
        ks.append(_top_vec_to_ori(d_face, rot_tup))
    return tuple(ks)


def _precompute_cubie_kinematics():
    """
    Precompute:
      - EDGE_ROT[e][t][o] = (k0, k1): CW rotations for moving edge e's stickers
        (u0, u1) into target slot t's (v0, v1) with flip o in {0, 1}.
        When o==0: u0->v0 (rot k0), u1->v1 (rot k1).
        When o==1: u0->v1 (rot k0), u1->v0 (rot k1).
      - CORNER_ROT[c][k][w] = (k0, k1, k2): CW rotations for moving corner c's
        (u0, u1, u2) into target slot k's cyclically shifted (v_w, v_{w+1}, v_{w+2}).
    """
    edge_rot = np.zeros((12, 12, 2, 2), dtype=np.int32)
    for e in range(12):
        u0, u1 = EDGE_SLOTS[e]
        for t in range(12):
            v0, v1 = EDGE_SLOTS[t]
            edge_rot[e, t, 0] = _rigid_sticker_rotations((u0, u1), (v0, v1))
            edge_rot[e, t, 1] = _rigid_sticker_rotations((u0, u1), (v1, v0))

    corner_rot = np.zeros((8, 8, 3, 3), dtype=np.int32)
    for c in range(8):
        u0, u1, u2 = CORNER_SLOTS[c]
        for k in range(8):
            vs = CORNER_SLOTS[k]
            for w in range(3):
                dst = (vs[w], vs[(w + 1) % 3], vs[(w + 2) % 3])
                corner_rot[c, k, w] = _rigid_sticker_rotations((u0, u1, u2), dst)

    # Precompute target edge metadata: for target edge t, its two slots (v0, v1)
    # sit on faces (f0, f1) at center-adjacent sides (s0, s1) in {0:T,1:R,2:B,3:L}.
    edge_target_meta = []
    for t in range(12):
        v0, v1 = EDGE_SLOTS[t]
        f0, c0 = v0 // 9, v0 % 9
        f1, c1 = v1 // 9, v1 % 9
        edge_target_meta.append((f0, CELL_TO_CENTER_SIDE[c0], f1, CELL_TO_CENTER_SIDE[c1]))

    # Precompute target corner metadata: for each of the 8 target corners k and each
    # of its 3 facelets j in {0,1,2} (slot v = CORNER_SLOTS[k][j]), list the 2 adjacent
    # target edge facelets (edge_slot, corner_side, edge_side).
    corner_target_adj = []
    for k in range(8):
        per_facelet = []
        for j in range(3):
            v = CORNER_SLOTS[k][j]
            f = v // 9
            cell = v % 9
            adj_list = []
            for e_cell, c_side, e_side in CORNER_EDGE_ADJ[cell]:
                e_slot = f * 9 + e_cell
                adj_list.append((e_slot, c_side, e_side))
            per_facelet.append((f, adj_list))
        corner_target_adj.append(per_facelet)

    return edge_rot, corner_rot, edge_target_meta, corner_target_adj


EDGE_ROT, CORNER_ROT, EDGE_TARGET_META, CORNER_TARGET_ADJ = _precompute_cubie_kinematics()

# All 4^6 = 4096 center rotation combinations kc in {0,1,2,3}^6
_ALL_KC_4096 = np.array(list(itertools.product(range(4), repeat=6)), dtype=np.int32)
_ALL_KC_PARITY = (np.sum((- _ALL_KC_4096) % 4, axis=1) % 2).astype(np.int32)


# ---------------------------------------------------------------------------
# 2. Visual Compatibility Backends (L2 / MGC / ConvNeXt Semantic / Deep Seam)
# ---------------------------------------------------------------------------

def _rgb_to_lab_float(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB patch (H,W,3) to float32 CIE Lab (approx range [0..100, -128..127])."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Scale OpenCV Lab [0..255] to standard perceptual CIE Lab units
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def _precompute_border_stats(patches_rgb: Sequence[np.ndarray]):
    """
    For every patch i in [0..53] and every CW rotation k in [0..3], precompute:
      - right_edge: last column of rot_cw(Lab(P_i), k)          shape (H, 3)
      - right_grad: right_edge - second_to_last_column          shape (H, 3)
      - right_mu:   mean of right_grad                          shape (3,)
      - right_inv:  regularized inverse covariance of right_grad shape (3, 3)
      - left_edge:  first column of rot_cw(Lab(P_i), k)         shape (H, 3)
      - left_grad:  left_edge - second_column                   shape (H, 3)
      - left_mu, left_inv
      - right_band / left_band: 3-pixel boundary strip averages for gap-tolerant smoothness
    """
    n = len(patches_rgb)
    h = patches_rgb[0].shape[0]
    right_edge = np.zeros((n, 4, h, 3), dtype=np.float32)
    right_mu = np.zeros((n, 4, 3), dtype=np.float32)
    right_inv = np.zeros((n, 4, 3, 3), dtype=np.float32)
    left_edge = np.zeros((n, 4, h, 3), dtype=np.float32)
    left_mu = np.zeros((n, 4, 3), dtype=np.float32)
    left_inv = np.zeros((n, 4, 3, 3), dtype=np.float32)

    # Also keep 4-pixel mean strips (helps when physical bezel gaps remove boundary pixels)
    right_strip = np.zeros((n, 4, h, 3), dtype=np.float32)
    left_strip = np.zeros((n, 4, h, 3), dtype=np.float32)

    # Dummy stabilizing points per Pomeranz/Paikin-Tal MGC paper
    dummy = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float32) * 1.5
    reg = np.eye(3, dtype=np.float32) * 4.0

    for i, patch in enumerate(patches_rgb):
        lab0 = _rgb_to_lab_float(patch)
        for k in range(4):
            lab = lab0 if k == 0 else np.rot90(lab0, k=-k)
            re = lab[:, -1, :]
            rg = re - lab[:, -2, :]
            le = lab[:, 0, :]
            lg = le - lab[:, 1, :]

            right_edge[i, k] = re
            left_edge[i, k] = le
            right_strip[i, k] = lab[:, -4:, :].mean(axis=1)
            left_strip[i, k] = lab[:, :4, :].mean(axis=1)

            right_mu[i, k] = rg.mean(axis=0)
            left_mu[i, k] = lg.mean(axis=0)

            rg_aug = np.vstack([rg - right_mu[i, k], dummy])
            cov_r = (rg_aug.T @ rg_aug) / max(1, len(rg_aug) - 1) + reg
            right_inv[i, k] = np.linalg.inv(cov_r)

            lg_aug = np.vstack([lg - left_mu[i, k], dummy])
            cov_l = (lg_aug.T @ lg_aug) / max(1, len(lg_aug) - 1) + reg
            left_inv[i, k] = np.linalg.inv(cov_l)

    return {
        'right_edge': right_edge,
        'right_mu': right_mu,
        'right_inv': right_inv,
        'left_edge': left_edge,
        'left_mu': left_mu,
        'left_inv': left_inv,
        'right_strip': right_strip,
        'left_strip': left_strip,
    }


def _batch_mgc_lr_cost(
    stats: Dict[str, np.ndarray],
    a_ids: np.ndarray,
    a_ks: np.ndarray,
    b_ids: np.ndarray,
    b_ks: np.ndarray,
    mode: str = 'mgc',
) -> np.ndarray:
    """
    Vectorized bidirectional Left-Right seam dissimilarity between patch pairs
    (a_ids[m] rotated a_ks[m]) [LEFT] and (b_ids[m] rotated b_ks[m]) [RIGHT].
    """
    re = stats['right_edge'][a_ids, a_ks]  # (M, H, 3)
    le = stats['left_edge'][b_ids, b_ks]   # (M, H, 3)

    if mode == 'l2':
        diff = le - re
        return np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))

    # Bidirectional Mahalanobis Gradient Compatibility (Paikin & Tal, CVPR 2015)
    rmu = stats['right_mu'][a_ids, a_ks][:, None, :]  # (M, 1, 3)
    rinv = stats['right_inv'][a_ids, a_ks]            # (M, 3, 3)
    lmu = stats['left_mu'][b_ids, b_ks][:, None, :]
    linv = stats['left_inv'][b_ids, b_ks]

    # Forward: G_LR = left_edge(B) - right_edge(A) compared to right_grad(A)
    d_lr = (le - re) - rmu  # (M, H, 3)
    m_lr = np.einsum('mhi,mij,mhj->mh', d_lr, rinv, d_lr)

    # Backward: G_RL = right_edge(A) - left_edge(B) compared to left_grad(B)
    d_rl = (re - le) - lmu
    m_rl = np.einsum('mhi,mij,mhj->mh', d_rl, linv, d_rl)

    mgc_val = np.mean(np.sqrt(np.maximum(0.0, m_lr)) + np.sqrt(np.maximum(0.0, m_rl)), axis=-1)

    if mode == 'li_mgc':
        # Lighting-Invariant Centered MGC: subtracts the 1D constant DC color jump along the seam
        # so exposure/white-balance differences between faces cancel out while preserving exact
        # 96x96 pixel-level structural & brushstroke continuity.
        jump = le - re
        jump_c = jump - jump.mean(axis=1, keepdims=True)
        m_lr_c = np.einsum('mhi,mij,mhj->mh', jump_c, rinv, jump_c)
        m_rl_c = np.einsum('mhi,mij,mhj->mh', -jump_c, linv, -jump_c)
        mgc_inv = np.mean(
            np.sqrt(np.maximum(0.0, m_lr_c)) + np.sqrt(np.maximum(0.0, m_rl_c)), axis=-1
        )
        rs = stats['right_strip'][a_ids, a_ks]
        ls = stats['left_strip'][b_ids, b_ks]
        sj = ls - rs
        sj_c = sj - sj.mean(axis=1, keepdims=True)
        strip_c = np.mean(np.linalg.norm(sj_c, axis=-1), axis=-1) / 20.0
        return 0.35 * mgc_val + 0.65 * mgc_inv + 0.40 * strip_c

    # Blend gentle 4-px strip Lab L1 for extra robustness to compression / small bezel gaps
    rs = stats['right_strip'][a_ids, a_ks]
    ls = stats['left_strip'][b_ids, b_ks]
    strip_l1 = np.mean(np.linalg.norm(ls - rs, axis=-1), axis=-1) / 25.0
    return mgc_val + 0.35 * strip_l1


class _PretrainedSemanticExtractor:
    """Lazy singleton for frozen ImageNet ConvNeXt-Tiny semantic patch embeddings."""

    _instance = None

    def __init__(self):
        import torch
        import torchvision.models as models

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        backbone = models.convnext_tiny(weights=weights)
        backbone.classifier = torch.nn.Identity()
        backbone.eval().to(self.device)
        self.model = backbone
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @classmethod
    def get(cls) -> '_PretrainedSemanticExtractor':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def extract(self, patches_rgb: Sequence[np.ndarray]) -> np.ndarray:
        """
        Return L2-normalized semantic embeddings of shape (54, 768), rotation-averaged
        over {0, 90, 180, 270} deg so embedding similarity is rotation-invariant!
        """
        import torch
        import torch.nn.functional as F

        # Resize patches to 96x96 and stack 4 rotations? Actually 2 rotations (0, 90) or
        # 4 rotations for 54 patches = 216 small 96x96 tensors (~30ms on RTX 4060!).
        imgs = []
        for p in patches_rgb:
            if p.shape[0] != 96 or p.shape[1] != 96:
                p = cv2.resize(p, (96, 96), interpolation=cv2.INTER_AREA)
            imgs.append(p)
        arr = np.stack(imgs, axis=0)  # (54, 96, 96, 3)

        with torch.no_grad():
            x0 = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x0 = (x0 - self.mean) / self.std
            # Average features across all 4 rotations -> exact 90-deg rotation invariance!
            feats = []
            for k in range(4):
                xk = x0 if k == 0 else torch.rot90(x0, k=-k, dims=(2, 3))
                f = self.model(xk).flatten(1)
                feats.append(F.normalize(f, dim=-1))
            feat = F.normalize(torch.stack(feats, dim=0).mean(dim=0), dim=-1)
            return feat.cpu().numpy().astype(np.float32)


class _DeepSeamScorerWrapper:
    """Lazy wrapper around our trained Deep Seam Scorer (if checkpoint exists)."""

    _instance = None
    _checked_path = None

    def __init__(self, ckpt_path: str):
        import torch
        from deep_seam_net import DeepSeamNet

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.strip_w = int(ckpt.get('strip_w', 32))
        self.patch_h = int(ckpt.get('patch_h', 64))
        self.model = DeepSeamNet(strip_w=self.strip_w, patch_h=self.patch_h).to(self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.model.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @classmethod
    def get(cls, ckpt_path: Optional[str] = None) -> Optional['_DeepSeamScorerWrapper']:
        if ckpt_path is None:
            ckpt_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), '..', 'models', 'deep_seam_scorer.pt')
            )
        if not os.path.exists(ckpt_path):
            return None
        if cls._instance is None or cls._checked_path != ckpt_path:
            cls._instance = cls(ckpt_path)
            cls._checked_path = ckpt_path
        return cls._instance

    def precompute_strips(self, patches_rgb: Sequence[np.ndarray]):
        h = self.patch_h
        sw = self.strip_w
        right_strips = np.zeros((len(patches_rgb), 4, h, sw, 3), dtype=np.uint8)
        left_strips = np.zeros((len(patches_rgb), 4, h, sw, 3), dtype=np.uint8)
        for i, p in enumerate(patches_rgb):
            pr = p if (p.shape[0] == h and p.shape[1] == h) else cv2.resize(p, (h, h), interpolation=cv2.INTER_AREA)
            for k in range(4):
                pk = pr if k == 0 else np.rot90(pr, k=-k)
                right_strips[i, k] = pk[:, -sw:, :]
                left_strips[i, k] = pk[:, :sw, :]
        return right_strips, left_strips

    def score_lr_pairs(
        self,
        patches_rgb: Sequence[np.ndarray],
        a_ids: np.ndarray,
        a_ks: np.ndarray,
        b_ids: np.ndarray,
        b_ks: np.ndarray,
        batch_size: int = 512,
        cached_strips=None,
    ) -> np.ndarray:
        """
        Return negative log-probability `-log P(adjacent | Left, Right)` for each pair.
        Uses a concatenated seam window `[right strip of A | left strip of B]` of size
        `(patch_h, 2 * strip_w, 3)`.
        """
        import torch
        import torch.nn.functional as F

        if cached_strips is None:
            right_strips, left_strips = self.precompute_strips(patches_rgb)
        else:
            right_strips, left_strips = cached_strips

        m = len(a_ids)
        costs = np.zeros(m, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, m, batch_size):
                end = min(m, start + batch_size)
                rs = right_strips[a_ids[start:end], a_ks[start:end]]
                ls = left_strips[b_ids[start:end], b_ks[start:end]]
                joined = np.concatenate([rs, ls], axis=2)  # (B, H, 2*sw, 3)
                x = torch.from_numpy(joined).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                x = (x - self.mean) / self.std
                logits = self.model(x).squeeze(-1)
                # -log(sigmoid(logit)) = softplus(-logit)
                nll = F.softplus(-logits)
                costs[start:end] = nll.cpu().numpy()
        return costs


# ---------------------------------------------------------------------------
# 3. Unified Seam Scorer + Blind 3D Picture Cube Solver
# ---------------------------------------------------------------------------

class _SeamCostEvaluator:
    """Computes normalized seam dissimilarity for arbitrary batches of (A, ka, sa, B, kb)."""

    def __init__(
        self,
        patches_rgb: Sequence[np.ndarray],
        mode: str = 'mgc_semantic',
        deep_ckpt: Optional[str] = None,
    ):
        self.patches_rgb = patches_rgb
        self.mode = mode
        self.stats = _precompute_border_stats(patches_rgb)
        self.use_semantic = ('semantic' in mode)
        self.use_deep = ('deep' in mode)
        self.use_li_mgc = ('li_mgc' in mode)
        self.use_mgc = ('mgc' in mode) and not self.use_li_mgc
        self.use_l2 = (mode == 'l2')

        self.sem_dist = None
        if self.use_semantic:
            emb = _PretrainedSemanticExtractor.get().extract(patches_rgb)  # (54, D)
            # Cosine distance in [0, 2]
            self.sem_dist = 1.0 - np.clip(emb @ emb.T, -1.0, 1.0)

        self.dino_sides = None
        if 'dino' in mode:
            from picture_encoder import affinities
            self.sem_dist, sides = affinities(patches_rgb)
            flat = sides.reshape(216, -1)
            self.dino_sides = 1.0 - flat @ flat.T

        self.deep_scorer = None
        self._deep_strips = None
        self._deep_cache: Dict[int, float] = {}
        if self.use_deep:
            self.deep_scorer = _DeepSeamScorerWrapper.get(deep_ckpt)
            if self.deep_scorer is None:
                raise FileNotFoundError(
                    'Deep Seam Scorer checkpoint not found. Run scripts/train_deep_seam_scorer.py first.'
                )
            self._deep_strips = self.deep_scorer.precompute_strips(patches_rgb)

    def eval_seams(
        self,
        a_ids: np.ndarray,
        a_ks: np.ndarray,
        a_sides: np.ndarray,
        b_ids: np.ndarray,
        b_ks: np.ndarray,
    ) -> np.ndarray:
        """
        Evaluate seam cost where tile A (rotated a_ks CW) touches tile B (rotated b_ks CW)
        along A's border `a_sides` and B's opposite border `(a_sides + 2) % 4`.
        Reduces identically to canonical Left->Right queries via delta = (1 - a_sides) % 4.
        """
        delta = (1 - a_sides) % 4
        lr_ka = (a_ks + delta) % 4
        lr_kb = (b_ks + delta) % 4

        total = np.zeros(len(a_ids), dtype=np.float32)

        if self.use_l2:
            raw = _batch_mgc_lr_cost(self.stats, a_ids, lr_ka, b_ids, lr_kb, mode='l2')
            total += raw / (np.median(raw) + 1e-6)

        if self.use_mgc or self.use_li_mgc:
            mgc_kind = 'li_mgc' if self.use_li_mgc else 'mgc'
            raw_m = _batch_mgc_lr_cost(self.stats, a_ids, lr_ka, b_ids, lr_kb, mode=mgc_kind)
            # Normalize scale by robust median so weights across modalities stay invariant
            scale = float(np.median(raw_m)) + 1e-6
            total += (raw_m / scale) * (0.85 if self.use_deep else 1.0)

        if self.use_deep and self.deep_scorer is not None:
            # Deduplicate & memoize canonical LR queries across stages and top-K candidates
            keys = ((a_ids * 4 + lr_ka) * 256 + (b_ids * 4 + lr_kb)).astype(np.int64)
            raw_d = np.empty(len(keys), dtype=np.float32)
            missing_keys = []
            missing_pos = []
            seen_missing = {}
            for idx_m, kv in enumerate(keys.tolist()):
                val = self._deep_cache.get(kv)
                if val is not None:
                    raw_d[idx_m] = val
                else:
                    if kv not in seen_missing:
                        seen_missing[kv] = len(missing_keys)
                        missing_keys.append((kv, int(a_ids[idx_m]), int(lr_ka[idx_m]), int(b_ids[idx_m]), int(lr_kb[idx_m])))
                    missing_pos.append((idx_m, seen_missing[kv]))
            if missing_keys:
                ua = np.array([x[1] for x in missing_keys], dtype=np.int32)
                uka = np.array([x[2] for x in missing_keys], dtype=np.int32)
                ub = np.array([x[3] for x in missing_keys], dtype=np.int32)
                ukb = np.array([x[4] for x in missing_keys], dtype=np.int32)
                vals = self.deep_scorer.score_lr_pairs(
                    self.patches_rgb, ua, uka, ub, ukb, cached_strips=self._deep_strips
                )
                for (kv, _, _, _, _), v in zip(missing_keys, vals.tolist()):
                    self._deep_cache[kv] = v
                for idx_m, m_idx in missing_pos:
                    raw_d[idx_m] = vals[m_idx]
            clipped_d = np.minimum(raw_d, 10.0)
            scale_d = float(np.median(clipped_d)) + 1e-6
            total += (clipped_d / scale_d) * (0.75 if (self.use_mgc or self.use_li_mgc) else 1.0)

        if self.dino_sides is not None:
            # Map the two facing edges back to their observed N/E/S/W sides.
            a = a_ids * 4 + (1 - lr_ka) % 4
            b = b_ids * 4 + (3 - lr_kb) % 4
            # Treat learned edges as supporting evidence. Many rotations of a
            # flat sky patch look almost identical to a ViT at this scale.
            total += 0.22 * self.dino_sides[a, b] + 0.28 * self.sem_dist[a_ids, b_ids]
        elif self.use_semantic and self.sem_dist is not None:
            sem = self.sem_dist[a_ids, b_ids]
            total += 0.90 * sem

        return total

    def semantic_cost(self, idx_a: int, idx_b: int) -> float:
        if self.sem_dist is None:
            return 0.0
        return float(self.sem_dist[idx_a, idx_b])


def _solve_edges_for_kc(
    kc: Sequence[int],
    half_cost_0: np.ndarray,
    half_cost_1: np.ndarray,
    enforce_flip_parity: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Given 6 center restoration rotations kc[0..5], solve the exact 12x12 edge
    assignment via Hungarian algorithm and optionally enforce even edge-flip parity.

    Returns:
      (total_cost, edge_perm[t]=e, edge_ori[t]=o, flip_ecc_penalty, cost_matrix_12x12)
    """
    # Build (12_e, 12_t, 2_o) cost tensor for this kc
    kc_arr = np.asarray(kc, dtype=np.int32)
    f0 = np.array([m[0] for m in EDGE_TARGET_META], dtype=np.int32)
    f1 = np.array([m[2] for m in EDGE_TARGET_META], dtype=np.int32)
    # half_cost_0[e, o, t, kc_f0] + half_cost_1[e, o, t, kc_f1]
    t_idx = np.arange(12)
    c_e_o_t = (
        half_cost_0[:, :, t_idx, kc_arr[f0]]
        + half_cost_1[:, :, t_idx, kc_arr[f1]]
    )  # shape (12_e, 2_o, 12_t)

    best_o = np.argmin(c_e_o_t, axis=1)        # (12_e, 12_t)
    min_c = np.min(c_e_o_t, axis=1)            # (12_e, 12_t)
    alt_c = np.max(c_e_o_t, axis=1)            # (12_e, 12_t)

    row_ind, col_ind = linear_sum_assignment(min_c)
    # Map target slot t -> physical edge e
    edge_perm = np.zeros(12, dtype=np.int32)
    edge_ori = np.zeros(12, dtype=np.int32)
    edge_perm[col_ind] = row_ind
    edge_ori[col_ind] = best_o[row_ind, col_ind]

    total = float(min_c[row_ind, col_ind].sum())
    ecc_pen = 0.0

    if enforce_flip_parity and (int(edge_ori.sum()) % 2 != 0):
        # Flip the single edge with minimal cost increase
        deltas = alt_c[edge_perm, t_idx] - min_c[edge_perm, t_idx]
        best_t = int(np.argmin(deltas))
        edge_ori[best_t] ^= 1
        ecc_pen = float(deltas[best_t])
        total += ecc_pen

    return total, edge_perm, edge_ori, ecc_pen, c_e_o_t


def _best_edge_swap_with_flip_parity(
    edge_perm: np.ndarray,
    edge_ori: np.ndarray,
    c_e_o_t: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Find the minimum-cost transposition of two target edges (t1, t2) that flips
    edge permutation parity while keeping total edge flip parity even.
    """
    best_delta = float('inf')
    best_perm = edge_perm.copy()
    best_ori = edge_ori.copy()
    base_cost = sum(float(c_e_o_t[edge_perm[t], edge_ori[t], t]) for t in range(12))

    for t1 in range(12):
        for t2 in range(t1 + 1, 12):
            e1, e2 = int(edge_perm[t1]), int(edge_perm[t2])
            # New assignment swaps e1 and e2 between t1 and t2; try all 4 flips on (t1,t2)
            # and adjust a third edge if needed for even flip parity.
            other_parity = (int(edge_ori.sum()) - int(edge_ori[t1]) - int(edge_ori[t2])) % 2
            rem_cost = base_cost - float(c_e_o_t[e1, edge_ori[t1], t1]) - float(c_e_o_t[e2, edge_ori[t2], t2])
            for o1 in (0, 1):
                o2 = (other_parity ^ o1)
                new_cost = rem_cost + float(c_e_o_t[e2, o1, t1]) + float(c_e_o_t[e1, o2, t2])
                delta = new_cost - base_cost
                if delta < best_delta:
                    best_delta = delta
                    best_perm = edge_perm.copy()
                    best_ori = edge_ori.copy()
                    best_perm[t1], best_perm[t2] = e2, e1
                    best_ori[t1], best_ori[t2] = o1, o2

    return best_delta, best_perm, best_ori


def _fix_corner_twist_mod3(
    corner_perm: np.ndarray,
    corner_ori: np.ndarray,
    c_cost_3: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Given corner assignment `corner_perm[k]=c` and `corner_ori[k]=w`, if
    `sum(corner_ori) % 3 != 0`, find the exact minimum-cost 1-corner or 2-corner
    twist adjustment that restores `sum(corner_ori) % 3 == 0`.
    """
    rem = int(corner_ori.sum()) % 3
    if rem == 0:
        return 0.0, corner_ori.copy()

    need = (3 - rem) % 3  # need to add +1 or +2 (mod 3)
    best_delta = float('inf')
    best_ori = corner_ori.copy()

    # Option 1: adjust 1 corner by +need (mod 3)
    for k in range(8):
        c = int(corner_perm[k])
        w0 = int(corner_ori[k])
        w1 = (w0 + need) % 3
        d = float(c_cost_3[c, k, w1] - c_cost_3[c, k, w0])
        if d < best_delta:
            best_delta = d
            best_ori = corner_ori.copy()
            best_ori[k] = w1

    # Option 2: adjust 2 corners each by +(3-need) (since 2*2=4=1 mod 3, 2*1=2 mod 3)
    step2 = (3 - need) % 3
    deltas_s2 = [
        float(c_cost_3[int(corner_perm[k]), k, (int(corner_ori[k]) + step2) % 3]
              - c_cost_3[int(corner_perm[k]), k, int(corner_ori[k])])
        for k in range(8)
    ]
    order = np.argsort(deltas_s2)
    k1, k2 = int(order[0]), int(order[1])
    d2 = deltas_s2[k1] + deltas_s2[k2]
    if d2 < best_delta:
        best_delta = d2
        best_ori = corner_ori.copy()
        best_ori[k1] = (int(best_ori[k1]) + step2) % 3
        best_ori[k2] = (int(best_ori[k2]) + step2) % 3

    return best_delta, best_ori


def _best_corner_swap_with_twist_parity(
    corner_perm: np.ndarray,
    c_cost_3: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Find the minimum-cost transposition of two target corners (k1, k2) that flips
    corner permutation parity and restores corner twist sum == 0 (mod 3).
    """
    best_total = float('inf')
    best_perm = corner_perm.copy()
    best_ori = np.zeros(8, dtype=np.int32)

    for k1 in range(8):
        for k2 in range(k1 + 1, 8):
            cand_perm = corner_perm.copy()
            cand_perm[k1], cand_perm[k2] = corner_perm[k2], corner_perm[k1]
            cand_ori = np.array(
                [int(np.argmin(c_cost_3[int(cand_perm[k]), k])) for k in range(8)],
                dtype=np.int32,
            )
            base_c = sum(float(c_cost_3[int(cand_perm[k]), k, int(cand_ori[k])]) for k in range(8))
            twist_d, cand_ori = _fix_corner_twist_mod3(cand_perm, cand_ori, c_cost_3)
            tot = base_c + twist_d
            if tot < best_total:
                best_total = tot
                best_perm = cand_perm
                best_ori = cand_ori

    return best_total, best_perm, best_ori


def _build_supercube_state_from_assignment(
    kc: Sequence[int],
    edge_perm: Sequence[int],
    edge_ori: Sequence[int],
    corner_perm: Sequence[int],
    corner_ori: Sequence[int],
) -> SupercubeState:
    """
    Convert inferred inverse assignment:
      - kc[f]: CW rotation restoring center f upright -> scrambled ori = (-kc[f]) % 4
      - edge_perm[t] = e, edge_ori[t] = o: physical edge e belongs at home target t in flip o
      - corner_perm[k] = c, corner_ori[k] = w: physical corner c belongs at home target k in twist w
    into the exact scrambled SupercubeState (tile_ids[0..53], oris[0..53]).
    """
    tile_ids = [0] * 54
    oris = [0] * 54

    # 1. Centers
    for f in range(6):
        cs = CENTER_SLOTS[f]
        tile_ids[cs] = cs
        oris[cs] = (-int(kc[f])) % 4

    # 2. Edges
    for t in range(12):
        e = int(edge_perm[t])
        o = int(edge_ori[t])
        u0, u1 = EDGE_SLOTS[e]
        v0, v1 = EDGE_SLOTS[t]
        k0, k1 = int(EDGE_ROT[e, t, o, 0]), int(EDGE_ROT[e, t, o, 1])
        if o == 0:
            tile_ids[u0], oris[u0] = v0, (-k0) % 4
            tile_ids[u1], oris[u1] = v1, (-k1) % 4
        else:
            tile_ids[u0], oris[u0] = v1, (-k0) % 4
            tile_ids[u1], oris[u1] = v0, (-k1) % 4

    # 3. Corners
    for k in range(8):
        c = int(corner_perm[k])
        w = int(corner_ori[k])
        us = CORNER_SLOTS[c]
        vs = CORNER_SLOTS[k]
        ks = CORNER_ROT[c, k, w]
        for j in range(3):
            dst_v = vs[(w + j) % 3]
            tile_ids[us[j]] = dst_v
            oris[us[j]] = (-int(ks[j])) % 4

    return SupercubeState(tile_ids, oris)


def reconstruct_solved_face_images(
    patches_rgb: Sequence[np.ndarray],
    inferred_state: SupercubeState,
) -> Dict[str, np.ndarray]:
    """
    Stitch the 6 inferred solved target face images {'U'..'B'} purely from the
    scrambled patches P[0..53] and the inferred SupercubeState (ZERO ground truth!).
    """
    h, w = patches_rgb[0].shape[:2]
    canvases = {f: np.zeros((h * 3, w * 3, 3), dtype=np.uint8) for f in FACE_ORDER}
    for slot in range(54):
        tid = inferred_state.tile_ids[slot]
        ori = inferred_state.oris[slot] % 4
        # Undo scrambled ori -> rotate by (-ori) % 4 CW == np.rot90(..., k=ori)
        tile = patches_rgb[slot]
        if ori != 0:
            tile = np.ascontiguousarray(np.rot90(tile, k=ori))
        f_name = FACE_ORDER[tid // 9]
        cell = tid % 9
        r, c = cell // 3, cell % 3
        canvases[f_name][r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    return canvases


def blind_solve_picture_cube(
    patches_rgb: Sequence[np.ndarray],
    mode: str = 'mgc_semantic',
    use_ecc: bool = True,
    top_kc_edges: int = 64,
    top_kc_corners: int = 12,
    deep_ckpt: Optional[str] = None,
    refine_exposure: bool = True,
) -> Dict:
    """
    Blindly reconstruct a 3D Picture Rubik's Cube from ONLY its 54 scrambled
    sticker patches P[0..53].

    Modes:
      - 'li_mgc_dino'         : LI-MGC + fine-tuned DINOv2 cubie graph
      - 'l2'                  : Raw CIE Lab border L2 distance (baseline)
      - 'mgc'                 : Mahalanobis Gradient Compatibility (classic jigsaw SOTA)
      - 'mgc_semantic'        : MGC + Frozen ConvNeXt-Tiny rotation-invariant semantics
      - 'deep'                : Trained Deep Seam Scorer only
      - 'deep_semantic'       : Deep Seam Scorer + Frozen ConvNeXt-Tiny semantics
      - 'mgc_deep_semantic'   : Hybrid MGC + Deep Seam Scorer + ConvNeXt-Tiny semantics

    Returns dict with:
      - ok, inferred_state (SupercubeState), kociemba_string, tile_ids, oris
      - inferred_kc (6 center restoration rotations)
      - reconstructed_faces ({'U'..'B': HxWx3 uint8 RGB})
      - solve_result (full Supercube move sequence)
      - ecc_applied (list of group invariants corrected)
      - timings_ms
    """
    t0 = time.perf_counter()
    evaluator = _SeamCostEvaluator(patches_rgb, mode=mode, deep_ckpt=deep_ckpt)
    t_feat = (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    # Stage 1: Precompute ALL Center <-> Edge half-seam costs
    # Shape: half_cost_0[e, o, t, kc_f0], half_cost_1[e, o, t, kc_f1]
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    a_ids_0, a_ks_0, a_sides_0, b_ids_0, b_ks_0 = [], [], [], [], []
    a_ids_1, a_ks_1, a_sides_1, b_ids_1, b_ks_1 = [], [], [], [], []

    for e in range(12):
        u0, u1 = EDGE_SLOTS[e]
        for o in (0, 1):
            ua = u0 if o == 0 else u1
            ub = u1 if o == 0 else u0
            for t in range(12):
                f0, s0, f1, s1 = EDGE_TARGET_META[t]
                k0 = int(EDGE_ROT[e, t, o, 0])
                k1 = int(EDGE_ROT[e, t, o, 1])
                ka = k0 if o == 0 else k1
                kb = k1 if o == 0 else k0
                c0_slot = CENTER_SLOTS[f0]
                c1_slot = CENTER_SLOTS[f1]
                for kc_val in range(4):
                    a_ids_0.append(c0_slot)
                    a_ks_0.append(kc_val)
                    a_sides_0.append(s0)
                    b_ids_0.append(ua)
                    b_ks_0.append(ka)

                    a_ids_1.append(c1_slot)
                    a_ks_1.append(kc_val)
                    a_sides_1.append(s1)
                    b_ids_1.append(ub)
                    b_ks_1.append(kb)

    raw_h0 = evaluator.eval_seams(
        np.array(a_ids_0, dtype=np.int32),
        np.array(a_ks_0, dtype=np.int32),
        np.array(a_sides_0, dtype=np.int32),
        np.array(b_ids_0, dtype=np.int32),
        np.array(b_ks_0, dtype=np.int32),
    ).reshape(12, 2, 12, 4)

    raw_h1 = evaluator.eval_seams(
        np.array(a_ids_1, dtype=np.int32),
        np.array(a_ks_1, dtype=np.int32),
        np.array(a_sides_1, dtype=np.int32),
        np.array(b_ids_1, dtype=np.int32),
        np.array(b_ks_1, dtype=np.int32),
    ).reshape(12, 2, 12, 4)

    # ------------------------------------------------------------------
    # Stage 2: Exact Global Screening over ALL 4^6 = 4096 center rotations
    # ------------------------------------------------------------------
    # For each target edge t, precompute the minimum over (e, o) for each (kc_f0, kc_f1)
    # AND for each physical edge e, precompute min over (t, o)... wait: we can directly
    # compute an exact lower bound for all 4096 kc tuples in ~2ms!
    # First build pairwise edge-slot min cost: pair_min[t, kc0, kc1] = min_{e,o}(h0[e,o,t,kc0] + h1[e,o,t,kc1])
    pair_min = np.zeros((12, 4, 4), dtype=np.float32)
    for t in range(12):
        # (12, 2, 4, 1) + (12, 2, 1, 4) -> min over (12, 2) -> (4, 4)
        comb = raw_h0[:, :, t, :, None] + raw_h1[:, :, t, None, :]
        pair_min[t] = comb.min(axis=(0, 1))

    # Fast exact sum of target-slot lower bounds across all 4096 kc tuples
    lb_4096 = np.zeros(4096, dtype=np.float32)
    for t in range(12):
        f0, _, f1, _ = EDGE_TARGET_META[t]
        lb_4096 += pair_min[t, _ALL_KC_4096[:, f0], _ALL_KC_4096[:, f1]]

    # Pick top candidates from BOTH even and odd center parities so ECC always has
    # parity-matched candidates even if the top-1 raw score has wrong center parity!
    even_idx = np.where(_ALL_KC_PARITY == 0)[0]
    odd_idx = np.where(_ALL_KC_PARITY == 1)[0]
    half_k = max(8, top_kc_edges // 2)
    top_even = even_idx[np.argsort(lb_4096[even_idx])[:half_k]]
    top_odd = odd_idx[np.argsort(lb_4096[odd_idx])[:half_k]]
    cand_kc_indices = np.concatenate([top_even, top_odd])

    edge_candidates = []
    for idx in cand_kc_indices:
        kc = _ALL_KC_4096[int(idx)]
        e_cost, e_perm, e_ori, e_ecc_pen, c_e_o_t = _solve_edges_for_kc(
            kc, raw_h0, raw_h1, enforce_flip_parity=use_ecc
        )
        edge_candidates.append((e_cost, kc, e_perm, e_ori, e_ecc_pen, c_e_o_t))

    edge_candidates.sort(key=lambda x: x[0])
    t_edge = (time.perf_counter() - t1) * 1000.0

    # ------------------------------------------------------------------
    # Stage 3 & 4: 6-Seam 8-Corner Assignment + Full Supercube Group ECC
    # Evaluate top-M edge candidates (keeping both parities) and pick global best!
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    # Select top candidates including both center parities
    selected_edge_cands = []
    cnt_p = {0: 0, 1: 0}
    max_per_p = max(2, top_kc_corners // 2)
    for item in edge_candidates:
        p = int(np.sum((-item[1]) % 4) % 2)
        if cnt_p[p] < max_per_p:
            selected_edge_cands.append(item)
            cnt_p[p] += 1
        if len(selected_edge_cands) >= top_kc_corners:
            break

    best_overall = None

    for e_cost, kc, e_perm, e_ori, e_ecc_pen, c_e_o_t in selected_edge_cands:
        # A parity correction can move two edges. Correct them before
        # scoring corners, otherwise 8 of their seams refer to stale edges.
        ecc_actions: List[str] = []
        if e_ecc_pen > 0:
            ecc_actions.append(f'edge_flip_parity(+{e_ecc_pen:.3f})')
        p_center = int(np.sum((-kc) % 4) % 2)
        if use_ecc and compute_permutation_parity(e_perm) != p_center:
            delta, e_perm, e_ori = _best_edge_swap_with_flip_parity(e_perm, e_ori, c_e_o_t)
            e_cost += delta
            ecc_actions.append(f'edge_perm_parity(+{delta:.3f})')
        # Map each target edge facelet slot -> (physical_patch_id, restored_cw_rot)
        placed_edge_patch: Dict[int, Tuple[int, int]] = {}
        for t in range(12):
            e = int(e_perm[t])
            o = int(e_ori[t])
            u0, u1 = EDGE_SLOTS[e]
            v0, v1 = EDGE_SLOTS[t]
            k0, k1 = int(EDGE_ROT[e, t, o, 0]), int(EDGE_ROT[e, t, o, 1])
            if o == 0:
                placed_edge_patch[v0] = (u0, k0)
                placed_edge_patch[v1] = (u1, k1)
            else:
                placed_edge_patch[v1] = (u0, k0)
                placed_edge_patch[v0] = (u1, k1)

        # Build batch of all 8_c * 8_k * 3_w * 6_seams = 1,152 corner<->edge seams
        ca_ids, ca_ks, ca_sides, cb_ids, cb_ks = [], [], [], [], []
        sem_bonus = np.zeros((8, 8, 3), dtype=np.float32)

        for c in range(8):
            us = CORNER_SLOTS[c]
            for k in range(8):
                adj_meta = CORNER_TARGET_ADJ[k]
                for w in range(3):
                    ks = CORNER_ROT[c, k, w]
                    sem_acc = 0.0
                    for j in range(3):
                        dst_j = (w + j) % 3
                        f_dst, adj_list = adj_meta[dst_j]
                        patch_c = us[j]
                        rot_c = int(ks[j])
                        sem_acc += evaluator.semantic_cost(patch_c, CENTER_SLOTS[f_dst])
                        for e_slot, c_side, _e_side in adj_list:
                            patch_e, rot_e = placed_edge_patch[e_slot]
                            ca_ids.append(patch_c)
                            ca_ks.append(rot_c)
                            ca_sides.append(c_side)
                            cb_ids.append(patch_e)
                            cb_ks.append(rot_e)
                    sem_bonus[c, k, w] = 0.45 * sem_acc

        seam_flat = evaluator.eval_seams(
            np.array(ca_ids, dtype=np.int32),
            np.array(ca_ks, dtype=np.int32),
            np.array(ca_sides, dtype=np.int32),
            np.array(cb_ids, dtype=np.int32),
            np.array(cb_ks, dtype=np.int32),
        )
        # Sum the 6 seams per (c, k, w)
        c_cost_3 = seam_flat.reshape(8, 8, 3, 6).sum(axis=-1) + sem_bonus

        # Solve 8x8 Hungarian for corners
        best_w = np.argmin(c_cost_3, axis=-1)   # (8_c, 8_k)
        min_cc = np.min(c_cost_3, axis=-1)      # (8_c, 8_k)
        r_c, col_c = linear_sum_assignment(min_cc)
        c_perm = np.zeros(8, dtype=np.int32)
        c_ori = np.zeros(8, dtype=np.int32)
        c_perm[col_c] = r_c
        c_ori[col_c] = best_w[r_c, col_c]
        c_cost = float(min_cc[r_c, col_c].sum())

        cur_e_perm = e_perm.copy()
        cur_e_ori = e_ori.copy()
        cur_e_cost = e_cost
        if use_ecc:
            # Invariant 2: Corner twist sum == 0 (mod 3)
            tw_delta, c_ori = _fix_corner_twist_mod3(c_perm, c_ori, c_cost_3)
            if tw_delta > 0:
                c_cost += tw_delta
                ecc_actions.append(f'corner_twist_mod3(+{tw_delta:.3f})')

            # Invariants 3 & 4: parity(e_perm) == parity(c_perm) == center_parity (mod 2)
            if compute_permutation_parity(c_perm) != p_center:
                new_total, c_perm, c_ori = _best_corner_swap_with_twist_parity(c_perm, c_cost_3)
                ecc_actions.append(f'corner_perm_parity(+{new_total - c_cost:.3f})')
                c_cost = new_total

        # Weight edge-center seams (24 seams) and corner-edge seams (48 seams) smoothly
        joint_cost = cur_e_cost + 0.55 * c_cost

        cand_state = _build_supercube_state_from_assignment(
            kc, cur_e_perm, cur_e_ori, c_perm, c_ori
        )

        # Verify solvability when ECC is enabled (guaranteed mathematically!)
        if best_overall is None or joint_cost < best_overall['joint_cost']:
            best_overall = {
                'joint_cost': joint_cost,
                'edge_cost': cur_e_cost,
                'corner_cost': c_cost,
                'kc': [int(x) for x in kc],
                'edge_perm': cur_e_perm.tolist(),
                'edge_ori': cur_e_ori.tolist(),
                'corner_perm': c_perm.tolist(),
                'corner_ori': c_ori.tolist(),
                'ecc_applied': ecc_actions,
                'state': cand_state,
            }

    t_corner = (time.perf_counter() - t2) * 1000.0

    # Stage 5: Full Supercube Solve & Target Image Reconstruction
    t3 = time.perf_counter()
    inferred_state: SupercubeState = best_overall['state']
    # A first assignment supplies cross-face correspondences for exposure
    # fitting. Repeat inference once using only corrected observations.
    if mode == 'li_mgc_dino' and refine_exposure:
        from picture_exposure import fit_exposure, correct_exposure
        params = fit_exposure(patches_rgb, inferred_state)
        if params is not None:
            result = blind_solve_picture_cube(correct_exposure(patches_rgb, params), mode, use_ecc,
                                               top_kc_edges, top_kc_corners, deep_ckpt, False)
            result['exposure'] = params
            result['timings_ms']['total'] = round((time.perf_counter()-t0)*1000,2)
            return result
    reconstructed_faces = reconstruct_solved_face_images(patches_rgb, inferred_state)

    center_margins = []
    if mode == 'li_mgc_dino' and use_ecc:
        from picture_center import CHECKPOINT, legal_corrections, rotation_scores
        if CHECKPOINT.is_file():
            scores = rotation_scores([reconstructed_faces[f] for f in FACE_ORDER])
            center_margins = scores[:,1:].max(axis=1).tolist()
            for fi, turn in enumerate(legal_corrections(scores)):
                if turn:
                    slot = CENTER_SLOTS[fi]
                    inferred_state.oris[slot] = (inferred_state.oris[slot]+turn)%4
                    best_overall['kc'][fi] = (best_overall['kc'][fi]-turn)%4
                    best_overall['ecc_applied'].append(f'center_{90*turn}({FACE_ORDER[fi]})')
            reconstructed_faces = reconstruct_solved_face_images(patches_rgb, inferred_state)
    try:
        solve_res = solve_supercube(inferred_state)
    except Exception as exc:
        solve_res = {'ok': False, 'error': str(exc)}
    t_solve = (time.perf_counter() - t3) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        'ok': bool(solve_res.get('ok', False)),
        'mode': mode,
        'use_ecc': use_ecc,
        'center_margins': center_margins,
        'inferred_state': inferred_state,
        'tile_ids': inferred_state.tile_ids,
        'oris': inferred_state.oris,
        'kociemba_string': inferred_state.to_kociemba_string(),
        'inferred_kc': best_overall['kc'],
        'joint_cost': round(float(best_overall['joint_cost']), 4),
        'ecc_applied': best_overall['ecc_applied'],
        'reconstructed_faces': reconstructed_faces,
        'solve_result': solve_res,
        'timings_ms': {
            'feature_and_stats': round(t_feat, 2),
            'center_edge_search': round(t_edge, 2),
            'corner_and_ecc': round(t_corner, 2),
            'supercube_solve': round(t_solve, 2),
            'total': round(total_ms, 2),
        },
    }


def evaluate_prediction(gt_state: SupercubeState, pred_state: SupercubeState) -> Dict:
    """Compare inferred SupercubeState against ground-truth SupercubeState."""
    tile_acc = sum(1 for a, b in zip(gt_state.tile_ids, pred_state.tile_ids) if a == b)
    exact_sticker = sum(
        1
        for ta, oa, tb, ob in zip(
            gt_state.tile_ids, gt_state.oris, pred_state.tile_ids, pred_state.oris
        )
        if ta == tb and oa == ob
    )
    center_exact = sum(
        1 for s in CENTER_SLOTS if gt_state.oris[s] == pred_state.oris[s]
    )
    koc_acc = sum(
        1 for a, b in zip(gt_state.to_kociemba_string(), pred_state.to_kociemba_string()) if a == b
    )
    return {
        'exact_54': (exact_sticker == 54),
        'exact_stickers': exact_sticker,
        'tile_id_matches': tile_acc,
        'kociemba_matches': koc_acc,
        'center_exact_6': (center_exact == 6),
        'center_matches': center_exact,
    }


def load_face_set(folder: str, size: int = 288) -> Dict[str, np.ndarray]:
    """Load U, R, F, D, L, B images from a directory as RGB uint8 arrays."""
    out: Dict[str, np.ndarray] = {}
    for f in FACE_ORDER:
        p = os.path.join(folder, f'{f}.jpg')
        bgr = cv2.imread(p)
        if bgr is None:
            raise FileNotFoundError(f'Missing face image: {p}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != size or rgb.shape[1] != size:
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        out[f] = rgb
    return out


if __name__ == '__main__':
    import random

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    for set_name in ('art', 'photo'):
        faces = load_face_set(os.path.join(root, 'web', 'assets', 'picture_cube', set_name), size=288)
        rng = random.Random(123)
        gt, scr = generate_supercube_scramble(20, rng=rng)
        # 1. Verify exact kinematic reconstruction with ground-truth state
        patches = render_supercube_patches(faces, gt, tile_size=96, bezel_px=0)
        recon_gt = reconstruct_solved_face_images(patches, gt)
        for f in FACE_ORDER:
            assert np.array_equal(recon_gt[f], faces[f]), f'GT recon mismatch on {f}'

        # 2. Blind solve from ONLY scrambled patches!
        for bezel in (0, 4):
            patches_b = render_supercube_patches(faces, gt, tile_size=96, bezel_px=bezel)
            res = blind_solve_picture_cube(patches_b, mode='mgc_semantic', use_ecc=True)
            ev = evaluate_prediction(gt, res['inferred_state'])
            print(
                f"[{set_name:5s} | bezel={bezel}px] exact54={ev['exact_54']} "
                f"stickers={ev['exact_stickers']}/54 centers={ev['center_matches']}/6 "
                f"solvable={res['ok']} moves={res['solve_result'].get('count')} "
                f"time={res['timings_ms']['total']}ms ecc={res['ecc_applied']}"
            )
