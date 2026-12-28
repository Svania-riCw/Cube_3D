#!/usr/bin/env python3
"""
Quantitative Ablation Benchmark for Innovation 1:
Untextured Pure 3D Geometry Blind Cube Solving (Zero RGB, Zero Pretrained Models).

Directly parses the real 3D building meshes (.glb) in demo/Heritage_3D/ and demo/CUBE_3D/,
performs exact top-down Z-buffer barycentric sampling along all 216 cut seams (strictly inset
from vertical cut walls), and evaluates 4 ablation variants across:
  - Suite A: All 6 curated Memory Palace preset cubes (5 random 16-move scrambles each = 30 trials)
  - Suite B: 30 random 6-building cubes sampled across all 147 landmarks (MVS, LiDAR, DA3, Mixed)

Writes a clean Markdown report to reports/geo_3d_blind_ablation.md.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "continuum" / "atlas" / "catalog.json"
RULES_PATH = ROOT / "journey" / "data" / "rules.json"
REPORT_PATH = ROOT / "reports" / "geo_3d_blind_ablation.md"

PRESET_CUBES = [
    ("silk-road", "古桥与丝路 (MVS)", "mvs", [3, 2, 1, 4, 5, 0]),
    ("nyc-mirror", "纽约·镜像空间 (USGS LiDAR)", "laser", [136, 135, 77, 139, 137, 138]),
    ("paris-lidar", "巴黎测绘 (IGN LiDAR)", "laser", [109, 116, 110, 114, 119, 112]),
    ("shanghai", "上海·浦江两岸 (OSM)", "designed", [140, 141, 142, 143, 144, 145]),
    ("wonders", "世界奇观精选 (DA3-Inferred)", "inferred", [7, 21, 95, 14, 81, 13]),
    ("eurasia-mvs", "欧亚古迹巡礼 (MVS)", "mvs", [104, 2, 105, 103, 107, 100]),
]

FACES = "URFDLB"

# Standard Kociemba corner and edge facelet indices (for exact 4-invariant Supercube ECC)
CORNER_FACELETS = [
    (8, 9, 20), (6, 18, 38), (0, 36, 47), (2, 45, 11),
    (29, 26, 15), (27, 44, 24), (33, 53, 42), (35, 17, 51),
]
CORNER_COLORS = [
    (0, 1, 2), (0, 2, 4), (0, 4, 5), (0, 5, 1),
    (3, 2, 1), (3, 4, 2), (3, 5, 4), (3, 1, 5),
]
EDGE_FACELETS = [
    (5, 10), (7, 19), (3, 37), (1, 46),
    (32, 16), (28, 25), (30, 43), (34, 52),
    (23, 12), (21, 41), (50, 39), (48, 14),
]
EDGE_COLORS = [
    (0, 1), (0, 2), (0, 4), (0, 5),
    (3, 1), (3, 2), (3, 4), (3, 5),
    (2, 1), (2, 4), (5, 4), (5, 1),
]
CORNER_LOOKUP = {}
for idx, cols in enumerate(CORNER_COLORS):
    for ori in range(3):
        rot_cols = (cols[(3 - ori) % 3], cols[(4 - ori) % 3], cols[(5 - ori) % 3])
        CORNER_LOOKUP[rot_cols] = (idx, ori)
EDGE_LOOKUP = {}
for idx, cols in enumerate(EDGE_COLORS):
    EDGE_LOOKUP[cols] = (idx, 0)
    EDGE_LOOKUP[(cols[1], cols[0])] = (idx, 1)


def perm_parity(perm: List[int]) -> int:
    inv = 0
    n = len(perm)
    for i in range(n):
        pi = perm[i]
        for j in range(i + 1, n):
            if perm[j] < pi:
                inv += 1
    return inv & 1


def validate_supercube(a: List[int]) -> bool:
    """
    Exact O(1) 4-Invariant Supercube Group Validator (identical to continuum/solver.js):
      1. Bijective cubie sets (8 distinct corners, 12 distinct edges, 6 fixed centers)
      2. sum(corner_ori) % 3 == 0
      3. sum(edge_ori) % 2 == 0
      4. parity(corner_perm) == parity(edge_perm)
      5. sum(center_quarter_turns) % 2 == parity(edge_perm)  [4th Supercube Invariant]
    """
    # Face color of each sticker slot s in 0..53
    cols = [x // 36 for x in a]
    for f in range(6):
        if cols[f * 9 + 4] != f:
            return False

    cp = []
    co_sum = 0
    for f0, f1, f2 in CORNER_FACELETS:
        hit = CORNER_LOOKUP.get((cols[f0], cols[f1], cols[f2]))
        if hit is None:
            return False
        cp.append(hit[0])
        co_sum += hit[1]
    if len(set(cp)) != 8 or (co_sum % 3) != 0:
        return False

    ep = []
    eo_sum = 0
    for f0, f1 in EDGE_FACELETS:
        hit = EDGE_LOOKUP.get((cols[f0], cols[f1]))
        if hit is None:
            return False
        ep.append(hit[0])
        eo_sum += hit[1]
    if len(set(ep)) != 12 or (eo_sum & 1) != 0:
        return False

    ep_par = perm_parity(ep)
    if perm_parity(cp) != ep_par:
        return False

    center_sum = sum(a[f * 9 + 4] & 3 for f in range(6))
    if (center_sum & 1) != ep_par:
        return False

    return True


def glb_path_for_site(site: dict) -> Path:
    if site["id"] < 6:
        return ROOT / "demo" / "Heritage_3D" / f"{site['model']}.glb"
    return ROOT / "demo" / "CUBE_3D" / f"{site['model']}.glb"


def load_glb_tile_meshes(path: Path) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Parse a 9-tile GLB into [(verts (V,3), normals (V,3), tris (T,3)), ...] for tiles 0..8."""
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_start = 20 + jlen + 8

    def read_accessor(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bin_start + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ctype = acc["componentType"]
        dtype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[ctype]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        count = acc["count"]
        arr = np.frombuffer(data, dtype=dtype, count=count * ncomp, offset=offset)
        return arr.reshape(count, ncomp) if ncomp > 1 else arr

    tiles = []
    for node_idx in gltf["nodes"][0]["children"]:
        mesh = gltf["meshes"][gltf["nodes"][node_idx]["mesh"]]
        pos_list, norm_list, tri_list = [], [], []
        v_off = 0
        for prim in mesh["primitives"]:
            pos = read_accessor(prim["attributes"]["POSITION"]).astype(np.float32)
            if "NORMAL" in prim["attributes"]:
                nrm = read_accessor(prim["attributes"]["NORMAL"]).astype(np.float32)
            else:
                nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pos), 1))
            idx = read_accessor(prim["indices"]).astype(np.int32).reshape(-1, 3) + v_off
            pos_list.append(pos)
            norm_list.append(nrm)
            tri_list.append(idx)
            v_off += len(pos)
        tiles.append((np.vstack(pos_list), np.vstack(norm_list), np.vstack(tri_list)))
    return tiles


# Precompute 4-side sampling coordinates (outer ring at pad=0.020, inner ring at inD=0.044)
L_SAMPLES = 64
PAD = 0.020
IND = 0.044
E_PERP = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)]
E_PAR = [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)]


def _build_query_points() -> Tuple[np.ndarray, np.ndarray]:
    """Build (4, L, 2) outer and inner (x, y) sample coordinates in local tile frame [-0.5, +0.5]."""
    ts = np.linspace(-0.5 + PAD, 0.5 - PAD, L_SAMPLES, dtype=np.float32)
    outer = np.zeros((4, L_SAMPLES, 2), dtype=np.float32)
    inner = np.zeros((4, L_SAMPLES, 2), dtype=np.float32)
    # side 0 Top:    y = +0.5-pad, x from - to +
    outer[0, :, 0], outer[0, :, 1] = ts, 0.5 - PAD
    inner[0, :, 0], inner[0, :, 1] = ts, 0.5 - IND
    # side 1 Right:  x = +0.5-pad, y from + to -
    outer[1, :, 0], outer[1, :, 1] = 0.5 - PAD, -ts
    inner[1, :, 0], inner[1, :, 1] = 0.5 - IND, -ts
    # side 2 Bottom: y = -0.5+pad, x from + to -
    outer[2, :, 0], outer[2, :, 1] = -ts, -0.5 + PAD
    inner[2, :, 0], inner[2, :, 1] = -ts, -0.5 + IND
    # side 3 Left:   x = -0.5+pad, y from - to +
    outer[3, :, 0], outer[3, :, 1] = -0.5 + PAD, ts
    inner[3, :, 0], inner[3, :, 1] = -0.5 + IND, ts
    return outer.reshape(-1, 2), inner.reshape(-1, 2)


QUERY_OUTER, QUERY_INNER = _build_query_points()
QUERY_ALL = np.vstack([QUERY_OUTER, QUERY_INNER])  # (512, 2)


def sample_tile_geometry_edges(verts: np.ndarray, norms: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Exact top-down Z-buffer barycentric raycast at all 512 border points (256 outer + 256 inner).
    Returns (4, L_SAMPLES, 6): [z, dz_perp, n_perp, n_par, n_z, occ].
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # 1. Fast XY border-strip bounding-box cull (discards ~85% of interior triangles)
    xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    border_thr = 0.5 - IND - 0.008
    near_border = (xmax >= border_thr) | (xmin <= -border_thr) | (ymax >= border_thr) | (ymin <= -border_thr)

    # Filter degenerate vertical wall triangles (projected 2D area ~ 0)
    e1x = v1[:, 0] - v0[:, 0]
    e1y = v1[:, 1] - v0[:, 1]
    e2x = v2[:, 0] - v0[:, 0]
    e2y = v2[:, 1] - v0[:, 1]
    denom = e1x * e2y - e2x * e1y
    keep = near_border & (np.abs(denom) > 1e-8)

    n_pts = QUERY_ALL.shape[0]
    best_z = np.full(n_pts, -1e9, dtype=np.float32)
    best_n = np.zeros((n_pts, 3), dtype=np.float32)
    best_n[:, 2] = 1.0
    best_occ = np.zeros(n_pts, dtype=np.float32)

    if np.any(keep):
        idx_k = np.nonzero(keep)[0]
        v0k = v0[idx_k]
        v1k = v1[idx_k]
        v2k = v2[idx_k]
        n0k = norms[tris[idx_k, 0]]
        n1k = norms[tris[idx_k, 1]]
        n2k = norms[tris[idx_k, 2]]
        # Ensure upward-facing geometric normal fallback if vertex normals point down
        fn = np.cross(v1k - v0k, v2k - v0k)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
        fn = fn / fn_len
        flip = fn[:, 2] < 0
        fn[flip] *= -1.0

        inv_d = 1.0 / denom[idx_k]
        e1xk, e1yk = e1x[idx_k], e1y[idx_k]
        e2xk, e2yk = e2x[idx_k], e2y[idx_k]
        xmn, xmx = xmin[idx_k], xmax[idx_k]
        ymn, ymx = ymin[idx_k], ymax[idx_k]

        qx = QUERY_ALL[:, 0]
        qy = QUERY_ALL[:, 1]

        # Vectorized chunked evaluation over border triangles
        chunk = 512
        eps = -1e-5
        for start in range(0, len(idx_k), chunk):
            end = min(start + chunk, len(idx_k))
            # Check bbox overlap: (P, C)
            in_box = (
                (qx[:, None] >= xmn[None, start:end] - 1e-5)
                & (qx[:, None] <= xmx[None, start:end] + 1e-5)
                & (qy[:, None] >= ymn[None, start:end] - 1e-5)
                & (qy[:, None] <= ymx[None, start:end] + 1e-5)
            )
            pi, ci = np.nonzero(in_box)
            if len(pi) == 0:
                continue
            ti = ci + start
            dx = qx[pi] - v0k[ti, 0]
            dy = qy[pi] - v0k[ti, 1]
            u = (dx * e2yk[ti] - dy * e2xk[ti]) * inv_d[ti]
            v = (e1xk[ti] * dy - e1yk[ti] * dx) * inv_d[ti]
            w = 1.0 - u - v
            hit = (u >= eps) & (v >= eps) & (w >= eps)
            if not np.any(hit):
                continue
            pi = pi[hit]
            ti = ti[hit]
            u = u[hit]
            v = v[hit]
            w = w[hit]
            zh = w * v0k[ti, 2] + u * v1k[ti, 2] + v * v2k[ti, 2]
            # Interpolate vertex normals and normalize
            nh = w[:, None] * n0k[ti] + u[:, None] * n1k[ti] + v[:, None] * n2k[ti]
            nl = np.linalg.norm(nh, axis=1, keepdims=True)
            bad_n = nl[:, 0] < 1e-5
            if np.any(bad_n):
                nh[bad_n] = fn[ti[bad_n]]
                nl[bad_n] = 1.0
            nh = nh / nl
            # Keep topmost Z-buffer hit per query point
            for k_hit in range(len(pi)):
                p = pi[k_hit]
                z_val = zh[k_hit]
                if z_val > best_z[p]:
                    best_z[p] = z_val
                    best_n[p] = nh[k_hit]
                    best_occ[p] = 1.0

    # Normalize height into [0, 1] matching continuum/core.js heightMat: clamp((z + 0.08)/1.85, 0, 1)
    z_norm = np.clip((best_z + 0.08) / 1.85, 0.0, 1.0)
    z_norm[best_occ < 0.5] = 0.0

    z_out = z_norm[: 4 * L_SAMPLES].reshape(4, L_SAMPLES)
    z_in = z_norm[4 * L_SAMPLES :].reshape(4, L_SAMPLES)
    occ_out = best_occ[: 4 * L_SAMPLES].reshape(4, L_SAMPLES)
    occ_in = best_occ[4 * L_SAMPLES :].reshape(4, L_SAMPLES)
    n_out = best_n[: 4 * L_SAMPLES].reshape(4, L_SAMPLES, 3)

    feats = np.zeros((4, L_SAMPLES, 6), dtype=np.float32)
    for side in range(4):
        px, py = E_PERP[side]
        tx, ty = E_PAR[side]
        z_s = z_out[side]
        zi_s = z_in[side]
        both = (occ_out[side] > 0.5) & (occ_in[side] > 0.5)
        dz = np.where(both, z_s - zi_s, 0.0)
        n_perp = n_out[side, :, 0] * px + n_out[side, :, 1] * py
        n_par = n_out[side, :, 0] * tx + n_out[side, :, 1] * ty
        n_z = n_out[side, :, 2]
        feats[side, :, 0] = z_s
        feats[side, :, 1] = dz
        feats[side, :, 2] = n_perp
        feats[side, :, 3] = n_par
        feats[side, :, 4] = n_z
        feats[side, :, 5] = occ_out[side]
    return feats


class SiteGeoCache:
    def __init__(self, catalog: List[dict]):
        self.catalog = catalog
        self.cache: Dict[int, np.ndarray] = {}

    def get(self, site_id: int) -> np.ndarray:
        """Returns (9, 4, L_SAMPLES, 6) geometry edge descriptors for a landmark."""
        if site_id not in self.cache:
            tiles = load_glb_tile_meshes(glb_path_for_site(self.catalog[site_id]))
            arr = np.stack([sample_tile_geometry_edges(v, n, t) for v, n, t in tiles], axis=0)
            self.cache[site_id] = arr
        return self.cache[site_id]


def scramble_edges(home_edges: np.ndarray, moves: List[str], rules: dict) -> np.ndarray:
    """
    home_edges: (54, 4, L, 6)
    Applies Rubik's cube scramble moves and returns (216, L, 6) observed directed edges.
    """
    arr = home_edges.copy()
    for m in moves:
        dest, turn = rules["m"][m]
        nxt = np.empty_like(arr)
        for i in range(54):
            t = turn[i]
            d = dest[i]
            for j in range(4):
                nxt[d, j] = arr[i, (j + 4 - t) % 4]
        arr = nxt
    return arr.reshape(216, L_SAMPLES, 6)


def compute_geo_cost_matrix(edges: np.ndarray, mode: str) -> np.ndarray:
    """
    Vectorized 216x216 pairwise cut-seam cost matrix.
    modes:
      - 'clay_2d': untextured constant clay RGB (all seams identical + 1e-6 tiny deterministic noise tie-break)
      - 'elev_only': 3D elevation z(s) + occupancy only (no slope, no TBN normal)
      - 'geo_full': full SO(2)-invariant 3D geometry (z + dz_perp + n_perp + n_par + n_z + occ)
    """
    if mode == "clay_2d":
        # Pure untextured white clay: RGB is identical everywhere, zero texture cue!
        rng = np.random.default_rng(12345)
        return rng.uniform(0.0, 1e-4, size=(216, 216)).astype(np.float64)

    # Reverse sample order on B for antiparallel pairing: q = L - 1 - p
    A = edges[:, None, :, :]          # (216, 1, L, 6)
    B = edges[None, :, ::-1, :]       # (1, 216, L, 6)

    occA = A[..., 5] > 0.5
    occB = B[..., 5] > 0.5
    both = occA & occB
    one = occA ^ occB
    empty = (~occA) & (~occB)

    z_diff = np.abs(A[..., 0] - B[..., 0])
    if mode == "elev_only":
        cost_both = 16.0 * z_diff
    else:
        dz_diff = np.abs(A[..., 1] + B[..., 1])
        np_diff = np.abs(A[..., 2] + B[..., 2])
        nt_diff = np.abs(A[..., 3] + B[..., 3])
        nz_diff = np.abs(A[..., 4] - B[..., 4])
        cost_both = 16.0 * z_diff + 9.0 * dz_diff + 1.35 * np_diff + 1.35 * nt_diff + 1.65 * nz_diff

    cost_one = 3.6 + 12.0 * z_diff
    per_sample = np.where(both, cost_both, np.where(one, cost_one, 0.08))
    return per_sample.mean(axis=-1).astype(np.float64)


class FastSupercubeSolver:
    """
    Exact Python + NumPy + SciPy mirror of continuum/solver.js matchCost(cost, enforceECC).
    Precompiles rules.json option tables into compact NumPy arrays so all 4096 center masks
    solve in ~25-60 ms!
    """

    def __init__(self, rules: dict):
        self.rules = rules
        sets = [rules["edges"], rules["corners"]]

        # Precompile edge (k=0) and corner (k=1) options.
        # Each edge option has exactly 2 terms, both referencing FIXED center stickers (center_face = to//9)!
        # Wait: verify that every edge term's `to` is a center sticker (cell == 4)!
        self.edge_opts = []  # 12 slots x 24 opts
        self.edge_dest = np.zeros((12, 24), dtype=np.int32)
        self.edge_term_from_edge = np.zeros((12, 24, 2), dtype=np.int32)
        self.edge_term_center_idx = np.zeros((12, 24, 2), dtype=np.int32)
        self.edge_term_side = np.zeros((12, 24, 2), dtype=np.int32)
        self.edge_changes = []

        for i, options in enumerate(rules["opts"][0]):
            ch_i = []
            for o_idx, (dest, tiles) in enumerate(options):
                self.edge_dest[i, o_idx] = dest
                changes = []
                t_list = []
                for j, (to, turn) in enumerate(tiles):
                    frm = sets[0][i][j]
                    changes.append((to, frm, turn))
                    cell = to % 9
                    x, y = cell % 3 - 1, cell // 3 - 1
                    for side in range(4):
                        if not ((y > 0 and side == 0) or (x < 0 and side == 1) or (y < 0 and side == 2) or (x > 0 and side == 3)):
                            continue
                        nb = to + [-3, 1, 3, -1][side]
                        assert nb % 9 == 4, f"Edge neighbor {nb} is not a center!"
                        t_list.append((4 * frm + ((side - turn + 4) % 4), nb // 9, side + 6))
                assert len(t_list) == 2
                for t_k, (fe, cf, sd) in enumerate(t_list):
                    self.edge_term_from_edge[i, o_idx, t_k] = fe
                    self.edge_term_center_idx[i, o_idx, t_k] = cf
                    self.edge_term_side[i, o_idx, t_k] = sd
                ch_i.append(changes)
            self.edge_changes.append(ch_i)

        # Precompile corner options (k=1): 8 slots x 24 opts, each has 6 terms referencing edge stickers!
        self.corner_dest = np.zeros((8, 24), dtype=np.int32)
        self.corner_term_from_edge = np.zeros((8, 24, 6), dtype=np.int32)
        self.corner_term_nb = np.zeros((8, 24, 6), dtype=np.int32)
        self.corner_term_side = np.zeros((8, 24, 6), dtype=np.int32)
        self.corner_changes = []

        for i, options in enumerate(rules["opts"][1]):
            ch_i = []
            for o_idx, (dest, tiles) in enumerate(options):
                self.corner_dest[i, o_idx] = dest
                changes = []
                t_list = []
                for j, (to, turn) in enumerate(tiles):
                    frm = sets[1][i][j]
                    changes.append((to, frm, turn))
                    cell = to % 9
                    x, y = cell % 3 - 1, cell // 3 - 1
                    for side in range(4):
                        if not ((y > 0 and side == 0) or (x < 0 and side == 1) or (y < 0 and side == 2) or (x > 0 and side == 3)):
                            continue
                        nb = to + [-3, 1, 3, -1][side]
                        t_list.append((4 * frm + ((side - turn + 4) % 4), nb, side + 6))
                assert len(t_list) == 6
                for t_k, (fe, nb, sd) in enumerate(t_list):
                    self.corner_term_from_edge[i, o_idx, t_k] = fe
                    self.corner_term_nb[i, o_idx, t_k] = nb
                    self.corner_term_side[i, o_idx, t_k] = sd
                ch_i.append(changes)
            self.corner_changes.append(ch_i)

        # Map each (dest, flip_idx) for edges: 12 dests x 2 flips -> option indices
        self.edge_pair_idx = np.zeros((12, 12, 2), dtype=np.int32)
        for i in range(12):
            counts = [0] * 12
            for o_idx in range(24):
                d = self.edge_dest[i, o_idx]
                self.edge_pair_idx[i, d, counts[d]] = o_idx
                counts[d] += 1

        self.corner_trip_idx = np.zeros((8, 8, 3), dtype=np.int32)
        for i in range(8):
            counts = [0] * 8
            for o_idx in range(24):
                d = self.corner_dest[i, o_idx]
                self.corner_trip_idx[i, d, counts[d]] = o_idx
                counts[d] += 1

    def solve(self, cost: np.ndarray, enforce_ecc: bool = True) -> Tuple[List[int], float, bool]:
        """
        Exhaustively searches all 4^6 = 4096 center orientations with branch-and-bound pruning
        and 26-cubie Hungarian assignment.
        Returns (a[54], mean_seam_score, is_supercube_valid).
        """
        # Precompute edge option term costs for all 4 possible turns of each center!
        # term_cost[t_k]: shape (12, 24, 4) where last dim is center_turn in 0..3
        e_tc0 = np.empty((12, 24, 4), dtype=np.float64)
        e_tc1 = np.empty((12, 24, 4), dtype=np.float64)
        for t in range(4):
            c0 = self.edge_term_center_idx[:, :, 0]
            e0 = (c0 * 9 + 4) * 4 + ((self.edge_term_side[:, :, 0] - t) % 4)
            e_tc0[:, :, t] = cost[self.edge_term_from_edge[:, :, 0], e0]

            c1 = self.edge_term_center_idx[:, :, 1]
            e1 = (c1 * 9 + 4) * 4 + ((self.edge_term_side[:, :, 1] - t) % 4)
            e_tc1[:, :, t] = cost[self.edge_term_from_edge[:, :, 1], e1]

        c0_idx = self.edge_term_center_idx[:, :, 0]
        c1_idx = self.edge_term_center_idx[:, :, 1]
        ep0 = self.edge_pair_idx[:, :, 0]
        ep1 = self.edge_pair_idx[:, :, 1]
        i12 = np.arange(12)[:, None]

        # Precompute masks in an order that finds low-cost solutions early?
        # Even better: evaluate all 4096 edge matrices quickly, or iterate sequentially with B&B!
        # Let's iterate sequentially with vectorized NumPy + branch-and-bound.
        best = float("inf")
        best_a = None
        best_valid = False

        # State arrays for corner lookup
        st_from = np.zeros(54, dtype=np.int32)
        st_turn = np.zeros(54, dtype=np.int32)
        for f in range(6):
            st_from[f * 9 + 4] = f * 9 + 4

        ct_fe = self.corner_term_from_edge
        ct_nb = self.corner_term_nb
        ct_sd = self.corner_term_side
        cp0 = self.corner_trip_idx[:, :, 0]
        cp1 = self.corner_trip_idx[:, :, 1]
        cp2 = self.corner_trip_idx[:, :, 2]
        i8 = np.arange(8)[:, None]

        # Pre-index for all 4096 masks: compute edge option costs fast
        for mask in range(4096):
            turns = (
                mask & 3,
                (mask >> 2) & 3,
                (mask >> 4) & 3,
                (mask >> 6) & 3,
                (mask >> 8) & 3,
                (mask >> 10) & 3,
            )
            # Lookup edge option costs (12, 24)
            t0 = np.array(turns, dtype=np.int32)[c0_idx]
            t1 = np.array(turns, dtype=np.int32)[c1_idx]
            opt_c = e_tc0[i12, np.arange(24)[None, :], t0] + e_tc1[i12, np.arange(24)[None, :], t1]

            # Best flip per (slot, dest): (12, 12)
            v0 = opt_c[i12, ep0]
            v1 = opt_c[i12, ep1]
            use1 = v1 < v0
            e_mat = np.where(use1, v1, v0)
            row_ind, col_ind = linear_sum_assignment(e_mat)
            e_cost = float(e_mat[row_ind, col_ind].sum())
            if e_cost >= best:
                continue

            # Write center + edge placements into state
            for f in range(6):
                st_turn[f * 9 + 4] = turns[f]
            for r_i, d_j in zip(row_ind, col_ind):
                o_idx = int(ep1[r_i, d_j] if use1[r_i, d_j] else ep0[r_i, d_j])
                for to, frm, trn in self.edge_changes[r_i][o_idx]:
                    st_from[to] = frm
                    st_turn[to] = trn

            # Compute corner option costs (8, 24)
            nb_edge = st_from[ct_nb] * 4 + ((ct_sd - st_turn[ct_nb]) & 3)
            c_opt = cost[ct_fe, nb_edge].sum(axis=2)

            cv0 = c_opt[i8, cp0]
            cv1 = c_opt[i8, cp1]
            cv2 = c_opt[i8, cp2]
            c_mat = np.minimum(np.minimum(cv0, cv1), cv2)
            cr, cc = linear_sum_assignment(c_mat)
            tot = e_cost + float(c_mat[cr, cc].sum())
            if tot >= best:
                continue

            # Write corner placements into state
            for r_i, d_j in zip(cr, cc):
                m_val = c_mat[r_i, d_j]
                if cv0[r_i, d_j] == m_val:
                    o_idx = int(cp0[r_i, d_j])
                elif cv1[r_i, d_j] == m_val:
                    o_idx = int(cp1[r_i, d_j])
                else:
                    o_idx = int(cp2[r_i, d_j])
                for to, frm, trn in self.corner_changes[r_i][o_idx]:
                    st_from[to] = frm
                    st_turn[to] = trn

            # Build inverse mapping a[from] = to*4 + (4 - turn)%4
            a = [0] * 54
            for to in range(54):
                a[int(st_from[to])] = to * 4 + ((4 - int(st_turn[to])) & 3)

            ok = validate_supercube(a)
            if enforce_ecc and not ok:
                continue
            best = tot
            best_a = a
            best_valid = ok

        assert best_a is not None
        return best_a, best / 72.0, best_valid


def ground_truth_a(moves: List[str], rules: dict) -> List[int]:
    """Compute exact ground-truth a[from] = to*4 + rot_to_home for a scramble."""
    # Track where home sticker i goes after applying moves:
    # In observe(): arr[dest[i]] gets tile from i rotated by turn[i].
    # In solver.js: state[to] = [from, t], and a[from] = to*4 + (4-t)%4.
    perm = [[i, 0] for i in range(54)]  # perm[slot] = [home_id, rot]
    for m in moves:
        dest, turn = rules["m"][m]
        nxt = [None] * 54
        for i in range(54):
            k, r = perm[i]
            nxt[dest[i]] = [k, (r + turn[i]) & 3]
        perm = nxt
    # Observed tile at scrambled slot `s` is home tile `k` rotated by `r`.
    # To restore it back to home slot `k`, we rotate by `(4 - r) % 4`?
    # Let's check directly against solver.js convention!
    # In solver.js: `a` maps observed slot `from` -> `home_slot * 4 + cw_rot_to_home`.
    # Wait: in observe(): after scramble, edge j of observed slot `d` came from edge `(j - r) % 4` of home tile `k`.
    # So to send observed slot `s` back to home slot `k`, home edge `side` matches observed edge `(side + r) % 4`.
    # In solver.js: side -> (side - turn) % 4, so turn = (4 - r) % 4, hence a[s] = k*4 + (4 - turn)%4 = k*4 + r!
    a = [0] * 54
    for s in range(54):
        k, r = perm[s]
        a[s] = k * 4 + r
    return a


def random_scramble(rng: random.Random, length: int = 16) -> List[str]:
    moves = []
    suffixes = ["", "2", "'"]
    while len(moves) < length:
        f = FACES[rng.randrange(6)]
        if moves and moves[-1][0] == f:
            continue
        moves.append(f + suffixes[rng.randrange(3)])
    return moves


def main():
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    solver = FastSupercubeSolver(rules)
    geo_cache = SiteGeoCache(catalog)
    rng = random.Random(42)

    # Sanity check ground_truth_a & validate_supercube across 50 random scrambles
    for _ in range(50):
        sc = random_scramble(rng, 16)
        gt = ground_truth_a(sc, rules)
        assert validate_supercube(gt), f"Ground truth failed validation on {sc}"

    # Verify exact match between ground_truth_a and solver on 1 real MVS cube first!
    test_ids = PRESET_CUBES[0][3]
    home = np.concatenate([geo_cache.get(sid) for sid in test_ids], axis=0)
    sc0 = random_scramble(rng, 16)
    gt0 = ground_truth_a(sc0, rules)
    obs0 = scramble_edges(home, sc0, rules)
    c0 = compute_geo_cost_matrix(obs0, "geo_full")
    pred0, score0, ok0 = solver.solve(c0, enforce_ecc=True)
    acc0 = sum(1 for x, y in zip(pred0, gt0) if x == y)
    print(f"[Sanity Check] Silk Road Pure 3D Geo + ECC: {acc0}/54, valid={ok0}, seam_cost={score0:.4f}")

    # Build trial list:
    # Suite A: 6 curated presets x 5 scrambles = 30 trials
    # Suite B: 30 random 6-building cubes across all 147 sites (6 MVS, 8 LiDAR, 10 DA3, 6 Mixed)
    by_kind = {"mvs": [], "laser": [], "inferred": [], "designed": []}
    for s in catalog:
        if glb_path_for_site(s).exists():
            by_kind[s["kind"]].append(s["id"])

    trials = []
    for pid, pname, pkind, pids in PRESET_CUBES:
        for rep in range(5):
            trials.append(("Preset", pname, pkind, pids, random_scramble(rng, 16)))

    for idx in range(6):
        trials.append(("Random-147", f"Random MVS #{idx+1}", "mvs", rng.sample(by_kind["mvs"], 6), random_scramble(rng, 16)))
    for idx in range(8):
        trials.append(("Random-147", f"Random LiDAR #{idx+1}", "laser", rng.sample(by_kind["laser"], 6), random_scramble(rng, 16)))
    for idx in range(10):
        trials.append(("Random-147", f"Random DA3 #{idx+1}", "inferred", rng.sample(by_kind["inferred"], 6), random_scramble(rng, 16)))
    all_ids = [s["id"] for s in catalog if glb_path_for_site(s).exists()]
    for idx in range(6):
        trials.append(("Random-147", f"Random Mixed #{idx+1}", "mixed", rng.sample(all_ids, 6), random_scramble(rng, 16)))

    methods = [
        ("2D RGB Baseline (Untextured Clay)", "clay_2d", False),
        ("3D Elevation Only z(s) (No Normal, No ECC)", "elev_only", False),
        ("3D Geometry (z+dz+TBN Normal, No ECC)", "geo_full", False),
        ("3D Geometry + Supercube ECC (Ours)", "geo_full", True),
    ]

    # Collect results
    stats = {m[0]: [] for m in methods}
    per_preset = {p[1]: {m[0]: [] for m in methods} for p in PRESET_CUBES}
    per_kind = {}

    t_start = time.perf_counter()
    print(f"Running {len(trials)} untextured 3D cube blind-solving trials x {len(methods)} ablation methods...")

    for t_idx, (suite, label, kind, sids, sc) in enumerate(trials):
        home_edges = np.concatenate([geo_cache.get(sid) for sid in sids], axis=0)
        obs_edges = scramble_edges(home_edges, sc, rules)
        gt = ground_truth_a(sc, rules)

        # Cache cost matrices per trial (geo_full is reused for No ECC vs + ECC)
        cost_cache = {}
        for m_name, mode, ecc in methods:
            t0 = time.perf_counter()
            if mode not in cost_cache:
                cost_cache[mode] = compute_geo_cost_matrix(obs_edges, mode)
            pred, seam_score, valid = solver.solve(cost_cache[mode], enforce_ecc=ecc)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            correct = sum(1 for x, y in zip(pred, gt) if x == y)
            exact = int(correct == 54)
            rec = {
                "suite": suite,
                "label": label,
                "kind": kind,
                "correct": correct,
                "exact": exact,
                "valid": int(valid),
                "ms": dt_ms,
                "seam": seam_score,
            }
            stats[m_name].append(rec)
            if suite == "Preset":
                per_preset[label][m_name].append(rec)
            per_kind.setdefault(kind, {m[0]: [] for m in methods})[m_name].append(rec)

        if (t_idx + 1) % 10 == 0 or t_idx + 1 == len(trials):
            ours = stats[methods[-1][0]]
            exact_so_far = sum(r["exact"] for r in ours)
            print(f"  [{t_idx+1:2d}/{len(trials)}] Ours Exact 54/54 so far: {exact_so_far}/{len(ours)} ({100*exact_so_far/len(ours):.1f}%)")

    total_sec = time.perf_counter() - t_start
    print(f"Finished all {len(trials)*len(methods)} solves in {total_sec:.1f}s (cached {len(geo_cache.cache)} unique GLB landmarks).")

    def agg(recs: List[dict]) -> dict:
        n = len(recs)
        return {
            "n": n,
            "exact_pct": 100.0 * sum(r["exact"] for r in recs) / n,
            "exact_cnt": sum(r["exact"] for r in recs),
            "sticker_pct": 100.0 * sum(r["correct"] for r in recs) / (54 * n),
            "valid_pct": 100.0 * sum(r["valid"] for r in recs) / n,
            "avg_ms": sum(r["ms"] for r in recs) / n,
        }

    # Build Markdown report
    lines = [
        "# Innovation 1: Untextured Pure 3D Geometry Blind Cube Solving — Quantitative Ablation Report",
        "",
        "> **Zero RGB textures, zero pretrained neural weights, zero reference images.**  ",
        f"> Evaluated directly on real 3D building `.glb` meshes ({len(geo_cache.cache)} unique sites from our 147-landmark catalog across MVS photogrammetry, USGS/IGN airborne LiDAR, DA3-Large depth reconstruction, and OSM architectural models).",
        "",
        "## 1. Method Formulation (SO(2)-Invariant Cut-Plane 3D Geometry Continuity)",
        "",
        "Each 3D building face is sliced into 9 rigid tiles in `[-0.5, +0.5]² × [0, z_max]`. After stripping all RGB textures into uniform white clay and scrambling the 3D Supercube (16 random moves), the solver extracts `L = 64` sample points strictly inset (`pad = 0.020`) from the vertical cut walls along each of the 216 directed tile edges. At every sample `s`, we project the 3D surface geometry into the edge's **SO(2)-invariant local TBN cut-plane frame** `(e_perp, e_par, e_z)`:",
        "",
        "$$\\mathbf{g}_e(s) = \\bigl[z(s),\\; \\partial_{\\perp} z(s),\\; n_{\\perp}(s),\\; n_{\\parallel}(s),\\; n_z(s),\\; \\text{occ}(s)\\bigr]$$",
        "",
        "Because adjacent tiles across a shared cut plane have antiparallel edge orientations (`e_perp^A = -e_perp^B`, `e_par^A = -e_par^B`), physical $C^1$ surface continuity enforces exact sign-flip invariants independent of arbitrary 90° tile rotations:",
        "",
        "$$z_A(s) = z_B(L-1-s), \\quad \\partial_{\\perp} z_A(s) = -\\partial_{\\perp} z_B(L-1-s), \\quad n_{\\perp,A}(s) = -n_{\\perp,B}(L-1-s), \\quad n_{\\parallel,A}(s) = -n_{\\parallel,B}(L-1-s), \\quad n_{z,A}(s) = n_{z,B}(L-1-s)$$",
        "",
        "The 216×216 geometric seam cost matrix is then solved globally over all $4^6 = 4096$ center orientations via 26-cubie Hungarian assignment with branch-and-bound pruning and our **exact $O(1)$ 4-Invariant Supercube ECC** (`sum(co)%3=0`, `sum(eo)%2=0`, `parity(cp)=parity(ep)`, `sum(center_rot)%2=parity(ep)`).",
        "",
        "## 2. Overall Ablation Results (All 60 Untextured 3D Cube Trials)",
        "",
        "| Method (ZERO RGB, ZERO Pretrained Models) | Exact 54/54 Solve Rate | Per-Sticker Acc | Group-Valid Rate | Avg Solve Time |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m_name, _, _ in methods:
        a = agg(stats[m_name])
        lines.append(
            f"| **{m_name}** | **{a['exact_pct']:.1f}%** ({a['exact_cnt']}/{a['n']}) | {a['sticker_pct']:.2f}% | {a['valid_pct']:.1f}% | {a['avg_ms']:.1f} ms |"
        )

    lines += [
        "",
        "## 3. Breakdown by Reconstruction Modality (All 60 Trials)",
        "",
        "| Reconstruction Modality | Trials | 2D Clay Baseline | 3D Elev Only (No ECC) | 3D Geo Full (No ECC) | **3D Geo + Supercube ECC (Ours)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    kind_names = {
        "mvs": "MVS Photogrammetry (Multi-View)",
        "laser": "Airborne LiDAR (USGS / IGN)",
        "inferred": "DA3-Large Monocular 3D",
        "designed": "OSM Architectural Modeling",
        "mixed": "Cross-Modality Mixed (147 Sites)",
    }
    for k in ["mvs", "laser", "inferred", "designed", "mixed"]:
        if k not in per_kind:
            continue
        row = [kind_names[k], str(len(per_kind[k][methods[0][0]]))]
        for m_name, _, _ in methods:
            a = agg(per_kind[k][m_name])
            row.append(f"{a['exact_pct']:.1f}% ({a['sticker_pct']:.1f}%)")
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | **{row[5]}** |")

    lines += [
        "",
        "## 4. Breakdown Across All 6 Curated Memory Palace Preset Cubes (5 Scrambles Each)",
        "",
        "| Preset Memory Palace Cube | 2D Clay Baseline | 3D Elev Only (No ECC) | 3D Geo Full (No ECC) | **3D Geo + Supercube ECC (Ours)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, pname, _, _ in PRESET_CUBES:
        row = [pname]
        for m_name, _, _ in methods:
            a = agg(per_preset[pname][m_name])
            row.append(f"{a['exact_cnt']}/{a['n']} ({a['sticker_pct']:.1f}%)")
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | **{row[4]}** |")

    lines += [
        "",
        f"*Reproducibility: `python3 scripts/benchmark_3d_geo_blind.py` (fixed seed `42`, runtime `{total_sec:.1f}s` on CPU, `{len(geo_cache.cache)}` real `.glb` landmarks rasterized).*",
        "",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}\n")
    print("\n".join(lines[19:48]))


if __name__ == "__main__":
    main()
