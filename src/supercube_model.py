#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exact 3D Supercube (Picture Rubik's Cube) rigid-body simulator & full solver.

Unlike a standard solid-color 3x3 cube, every sticker on a Picture Cube carries
both:
  - tile_id in [0..53]: its solved home facelet index (URFDLB order)
  - ori     in {0,1,2,3}: its clockwise 90-deg in-plane image rotation relative
                          to the canonical reading frame of the face it sits on.

All 18 Singmaster moves (U/R/F/D/L/B x {1, 2, '}) are derived directly from
right-handed 3D integer rotation matrices matching both src/cube_model.py and
web/cube3d.js, guaranteeing 100% geometric agreement with Three.js rendering.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import kociemba
import numpy as np

from cube_model import (
    FACE_ORDER,
    MOVE_MANUAL_ZH,
    _COORD_TO_IDX,
    _FACE_ROTATION,
    _IDX_TO_COORD,
    _rot_vec,
)

CENTER_SLOTS = [4, 13, 22, 31, 40, 49]
FACE_TO_IDX = {f: i for i, f in enumerate(FACE_ORDER)}

# Canonical 2D image frame (right, up, normal) on each of the 6 faces.
# Matches src/cube_model.py row/col indexing and web/cube3d.js sticker UVs:
#   - Moving +col in the 3x3 face grid moves along +right.
#   - Moving -row in the 3x3 face grid moves along +up (top of image).
#   - right x up == normal (right-handed on every face).
FACE_BASIS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = {
    'U': ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    'R': ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    'F': ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    'D': ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    'L': ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    'B': ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
}

# For each face, its 4 adjacent neighbors in (Top, Right, Bottom, Left) order
# matching side indices d in {0: Top, 1: Right, 2: Bottom, 3: Left} of its 3x3 image.
# Side direction vectors in 2D image space:
#   d=0 (Top):    +up
#   d=1 (Right):  +right
#   d=2 (Bottom): -up
#   d=3 (Left):   -right
SIDE_NAMES = ('T', 'R', 'B', 'L')


def _neg(v: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (-v[0], -v[1], -v[2])


def _ori_to_top_vec(face: str, ori: int) -> Tuple[int, int, int]:
    """3D vector pointing toward the painted 'top' edge of a sticker at `ori` CW turns."""
    right, up, _ = FACE_BASIS[face]
    o = ori % 4
    if o == 0:
        return up
    if o == 1:
        return right
    if o == 2:
        return _neg(up)
    return _neg(right)


def _top_vec_to_ori(face: str, vec: Tuple[int, int, int]) -> int:
    """Inverse of _ori_to_top_vec."""
    right, up, _ = FACE_BASIS[face]
    if vec == up:
        return 0
    if vec == right:
        return 1
    if vec == _neg(up):
        return 2
    if vec == _neg(right):
        return 3
    raise ValueError(f'Vector {vec} is not tangent to face {face}')


def _build_move_tables():
    """
    Precompute exact (dst_idx, delta_ori) for all 18 Singmaster moves.
    Under move m, sticker at src_idx moves to dst_idx with:
      new_tile[dst_idx] = old_tile[src_idx]
      new_ori[dst_idx]  = (old_ori[src_idx] + delta_ori[src_idx]) % 4
    """
    tables: Dict[str, Tuple[List[int], List[int]]] = {}
    for face, (axis, layer, cw_angle) in _FACE_ROTATION.items():
        for suffix, angle in (('', cw_angle), ("'", -cw_angle), ('2', 180)):
            move = face + suffix
            axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
            dst_map = list(range(54))
            d_ori = [0] * 54
            for src_idx, (x, y, z, nx, ny, nz) in enumerate(_IDX_TO_COORD):
                if (x, y, z)[axis_idx] == layer:
                    rx, ry, rz = _rot_vec(x, y, z, axis, angle)
                    rnx, rny, rnz = _rot_vec(nx, ny, nz, axis, angle)
                    dst_idx = _COORD_TO_IDX[(rx, ry, rz, rnx, rny, rnz)]
                    src_face = FACE_ORDER[src_idx // 9]
                    dst_face = FACE_ORDER[dst_idx // 9]
                    top0 = _ori_to_top_vec(src_face, 0)
                    rtop0 = _rot_vec(top0[0], top0[1], top0[2], axis, angle)
                    delta = _top_vec_to_ori(dst_face, rtop0)
                    dst_map[src_idx] = dst_idx
                    d_ori[src_idx] = delta
            tables[move] = (dst_map, d_ori)
    return tables


_MOVE_TABLES = _build_move_tables()


def _build_cubie_definitions():
    """
    Derive canonical 12 edge cubies and 8 corner cubies directly from 3D coordinates,
    including exact local neighbor relations with face centers.
    """
    # Group facelets by physical cubie (x, y, z)
    by_cubie: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, (x, y, z, nx, ny, nz) in enumerate(_IDX_TO_COORD):
        by_cubie.setdefault((x, y, z), []).append(idx)

    edges: List[Tuple[int, int]] = []
    corners: List[Tuple[int, int, int]] = []

    # Sort deterministically by smallest facelet index
    for pos, idxs in sorted(by_cubie.items(), key=lambda kv: min(kv[1])):
        if len(idxs) == 2:
            edges.append((idxs[0], idxs[1]))
        elif len(idxs) == 3:
            # Order corner facelets in cyclic CW order when looking at corner from outside
            # so twist=0,1,2 is geometrically consistent.
            a, b, c = idxs
            na = np.array(_IDX_TO_COORD[a][3:], dtype=np.int64)
            nb = np.array(_IDX_TO_COORD[b][3:], dtype=np.int64)
            nc = np.array(_IDX_TO_COORD[c][3:], dtype=np.int64)
            # Right-handed det([na, nb, nc]) > 0 means (a -> b -> c) is CCW from outside,
            # so (a, c, b) is CW from outside. Either consistent chirality works; pick det > 0.
            if int(round(float(np.linalg.det(np.stack([na, nb, nc]))))) < 0:
                b, c = c, b
            corners.append((a, b, c))

    assert len(edges) == 12, f'Expected 12 edges, got {len(edges)}'
    assert len(corners) == 8, f'Expected 8 corners, got {len(corners)}'
    return edges, corners


EDGE_SLOTS, CORNER_SLOTS = _build_cubie_definitions()

# Map facelet slot -> (face_idx, row, col)
SLOT_FACE = [i // 9 for i in range(54)]
SLOT_ROW = [(i % 9) // 3 for i in range(54)]
SLOT_COL = [(i % 9) % 3 for i in range(54)]

# Relative side of center (row=1, col=1) touched by each of the 4 edge cells on a face:
#   cell 1 (r=0,c=1) -> touches center side 0 (Top);    edge's side 2 (Bottom) touches center
#   cell 5 (r=1,c=2) -> touches center side 1 (Right);  edge's side 3 (Left)   touches center
#   cell 7 (r=2,c=1) -> touches center side 2 (Bottom); edge's side 0 (Top)    touches center
#   cell 3 (r=1,c=0) -> touches center side 3 (Left);   edge's side 1 (Right)  touches center
CELL_TO_CENTER_SIDE = {1: 0, 5: 1, 7: 2, 3: 3}
CENTER_SIDE_TO_CELL = {0: 1, 1: 5, 2: 7, 3: 3}

# For each corner local cell in {0, 2, 6, 8}, the two adjacent edge cells on the SAME face,
# plus which side of the corner touches which side of that edge:
#   corner_cell -> list of (edge_local_cell, corner_side, edge_side)
CORNER_EDGE_ADJ = {
    0: [(1, 1, 3), (3, 2, 0)],  # TL corner: Right(1)->Edge1 Left(3); Bottom(2)->Edge3 Top(0)
    2: [(1, 3, 1), (5, 2, 0)],  # TR corner: Left(3)->Edge1 Right(1); Bottom(2)->Edge5 Top(0)
    6: [(3, 0, 2), (7, 1, 3)],  # BL corner: Top(0)->Edge3 Bottom(2); Right(1)->Edge7 Left(3)
    8: [(5, 0, 2), (7, 3, 1)],  # BR corner: Top(0)->Edge5 Bottom(2); Left(3)->Edge7 Right(1)
}


class SupercubeState:
    """Exact 3x3 Supercube state: tile_id[0..53] and ori[0..53]."""

    def __init__(self, tile_ids: Optional[Sequence[int]] = None, oris: Optional[Sequence[int]] = None):
        if tile_ids is None:
            self.tile_ids = list(range(54))
        else:
            self.tile_ids = [int(x) for x in tile_ids]
        if oris is None:
            self.oris = [0] * 54
        else:
            self.oris = [int(x) % 4 for x in oris]
        assert len(self.tile_ids) == 54 and len(self.oris) == 54

    def copy(self) -> 'SupercubeState':
        return SupercubeState(self.tile_ids, self.oris)

    def is_solved(self) -> bool:
        return self.tile_ids == list(range(54)) and all(o == 0 for o in self.oris)

    def is_standard_solved(self) -> bool:
        return all(self.tile_ids[i] // 9 == i // 9 for i in range(54))

    def to_kociemba_string(self) -> str:
        return ''.join(FACE_ORDER[t // 9] for t in self.tile_ids)

    def center_orientations(self) -> List[int]:
        return [self.oris[s] for s in CENTER_SLOTS]

    def apply_move(self, move: str) -> 'SupercubeState':
        move = move.strip()
        if not move:
            return self.copy()
        dst_map, d_ori = _MOVE_TABLES[move]
        new_tiles = [0] * 54
        new_oris = [0] * 54
        for src in range(54):
            dst = dst_map[src]
            new_tiles[dst] = self.tile_ids[src]
            new_oris[dst] = (self.oris[src] + d_ori[src]) % 4
        return SupercubeState(new_tiles, new_oris)

    def apply_moves(self, moves: Sequence[str] | str) -> 'SupercubeState':
        if isinstance(moves, str):
            moves = [m for m in moves.strip().split() if m]
        cur = self
        for m in moves:
            cur = cur.apply_move(m)
        return cur


def generate_supercube_scramble(
    length: int = 20, rng: Optional[random.Random] = None
) -> Tuple[SupercubeState, List[str]]:
    """Generate a valid random scramble and return (SupercubeState, moves_list)."""
    r = rng if rng is not None else random
    faces = FACE_ORDER
    suffixes = ['', "'", '2']
    opposite = {'U': 'D', 'D': 'U', 'L': 'R', 'R': 'L', 'F': 'B', 'B': 'F'}
    moves: List[str] = []
    last_face = None
    second_last_face = None

    while len(moves) < length:
        f = r.choice(faces)
        if f == last_face:
            continue
        if second_last_face == f and last_face == opposite[f]:
            continue
        moves.append(f + r.choice(suffixes))
        second_last_face = last_face
        last_face = f

    state = SupercubeState().apply_moves(moves)
    return state, moves


def slice_to_face_moves(alg_tokens: Sequence[str]) -> List[str]:
    """
    Expand an algorithm containing slice moves (M, M', M2, E, E', E2, S, S', S2)
    and whole-cube rotations (x, y, z) into an equivalent pure outer-face
    move sequence (only U, R, F, D, L, B).
    """
    # Track current orientation mapping: logical_face -> physical_face
    orient = {f: f for f in FACE_ORDER}

    def rot_x(cw: bool):
        # x follows R (CW looking from +X): F->U->B->D->F
        if cw:
            orient['U'], orient['F'], orient['D'], orient['B'] = (
                orient['F'], orient['D'], orient['B'], orient['U']
            )
        else:
            orient['U'], orient['F'], orient['D'], orient['B'] = (
                orient['B'], orient['U'], orient['F'], orient['D']
            )

    def rot_y(cw: bool):
        # y follows U (CW looking from +Y): F->L->B->R->F
        if cw:
            orient['F'], orient['L'], orient['B'], orient['R'] = (
                orient['R'], orient['F'], orient['L'], orient['B']
            )
        else:
            orient['F'], orient['L'], orient['B'], orient['R'] = (
                orient['L'], orient['B'], orient['R'], orient['F']
            )

    def rot_z(cw: bool):
        # z follows F (CW looking from +Z): U->R->D->L->U
        if cw:
            orient['U'], orient['R'], orient['D'], orient['L'] = (
                orient['L'], orient['U'], orient['R'], orient['D']
            )
        else:
            orient['U'], orient['R'], orient['D'], orient['L'] = (
                orient['R'], orient['D'], orient['L'], orient['U']
            )

    out: List[str] = []

    def emit(logical_face: str, suffix: str):
        out.append(orient[logical_face] + suffix)

    for tok in alg_tokens:
        base = tok[0]
        suf = tok[1:]
        reps = 2 if suf == '2' else 1
        inv = (suf == "'")
        for _ in range(reps):
            if base in FACE_ORDER:
                emit(base, "'" if inv else '')
            elif base == 'M':
                # M follows L: M = R L' x'
                if not inv:
                    emit('R', '')
                    emit('L', "'")
                    rot_x(False)
                else:
                    emit('R', "'")
                    emit('L', '')
                    rot_x(True)
            elif base == 'E':
                # E follows D: E = U D' y'
                if not inv:
                    emit('U', '')
                    emit('D', "'")
                    rot_y(False)
                else:
                    emit('U', "'")
                    emit('D', '')
                    rot_y(True)
            elif base == 'S':
                # S follows F: S = F' B z
                if not inv:
                    emit('F', "'")
                    emit('B', '')
                    rot_z(True)
                else:
                    emit('F', '')
                    emit('B', "'")
                    rot_z(False)
            elif base == 'x':
                rot_x(not inv)
            elif base == 'y':
                rot_y(not inv)
            elif base == 'z':
                rot_z(not inv)
            else:
                raise ValueError(f'Unknown token: {tok}')

    # Must end back at identity whole-cube orientation for pure face equivalence
    assert all(orient[f] == f for f in FACE_ORDER), f'Non-identity cube rotation: {orient}'
    return simplify_moves(out)


def simplify_moves(moves: Sequence[str]) -> List[str]:
    """Cancel and merge adjacent moves on the same face (and commuting opposite faces)."""
    opposite = {'U': 'D', 'D': 'U', 'R': 'L', 'L': 'R', 'F': 'B', 'B': 'F'}
    suf_to_k = {'': 1, '2': 2, "'": 3}
    k_to_suf = {1: '', 2: '2', 3: "'"}

    stack: List[Tuple[str, int]] = []
    for m in moves:
        m = m.strip()
        if not m:
            continue
        f = m[0]
        k = suf_to_k[m[1:]]
        # Try merging with last move, or second-to-last if last is opposite face
        if stack and stack[-1][0] == f:
            nk = (stack[-1][1] + k) % 4
            stack.pop()
            if nk != 0:
                stack.append((f, nk))
        elif len(stack) >= 2 and stack[-1][0] == opposite[f] and stack[-2][0] == f:
            nk = (stack[-2][1] + k) % 4
            opp_item = stack.pop()
            stack.pop()
            if nk != 0:
                stack.append((f, nk))
            stack.append(opp_item)
        else:
            stack.append((f, k))
    return [f + k_to_suf[k] for f, k in stack]


def _generate_all_cube_rotations() -> List[Dict[str, str]]:
    """Return all 24 proper cube rotations as face-relabeling dicts old_face -> new_face."""
    # Generators: x (F->U->B->D), y (F->L->B->R)
    def compose(a: Dict[str, str], b: Dict[str, str]) -> Dict[str, str]:
        return {f: a[b[f]] for f in FACE_ORDER}

    gx = {'U': 'B', 'B': 'D', 'D': 'F', 'F': 'U', 'R': 'R', 'L': 'L'}
    gy = {'F': 'L', 'L': 'B', 'B': 'R', 'R': 'F', 'U': 'U', 'D': 'D'}
    ident = {f: f for f in FACE_ORDER}

    seen = {tuple(ident[f] for f in FACE_ORDER): ident}
    queue = [ident]
    while queue:
        cur = queue.pop(0)
        for g in (gx, gy):
            nxt = compose(g, cur)
            key = tuple(nxt[f] for f in FACE_ORDER)
            if key not in seen:
                seen[key] = nxt
                queue.append(nxt)
    assert len(seen) == 24
    return list(seen.values())


_CUBE_ROTATIONS_24 = _generate_all_cube_rotations()


def _conjugate_moves(moves: Sequence[str], face_map: Dict[str, str]) -> List[str]:
    return [face_map[m[0]] + m[1:] for m in moves]


def _build_verified_center_macros():
    """
    Build and mathematically verify pure outer-face center-twist macros:
      - single_180[face]: twists ONLY `face` center by +180 deg (delta=2)
      - pair_90[(f1, f2)]: twists `f1` by +90 deg (delta=1) and `f2` by -90 deg (delta=3)
    Every macro is exhaustively verified on SupercubeState()!
    """
    # 1. Base single-center 180 deg on U: (U R L U2 R' L')2 -> 12 moves!
    base_180 = "U R L U2 R' L' U R L U2 R' L'".split()
    st180 = SupercubeState().apply_moves(base_180)
    assert st180.tile_ids == list(range(54))
    assert all(
        st180.oris[i] == 0 for i in range(54) if i not in CENTER_SLOTS
    ), 'base_180 disturbed non-center sticker orientation!'
    c180 = st180.center_orientations()
    assert c180 == [2, 0, 0, 0, 0, 0], f'Unexpected base_180 effect: {c180}'

    # 2. Base two-center +-90 deg via classic commutator [M' E M, U] expanded to pure outer-face moves
    # M' E M U M' E' M U' (12 pure face moves after cancellation!)
    base_pair = slice_to_face_moves(["M'", 'E', 'M', 'U', "M'", "E'", 'M', "U'"])
    st_pair = SupercubeState().apply_moves(base_pair)
    assert st_pair.tile_ids == list(range(54)), 'base_pair moved a cubie!'
    assert all(
        st_pair.oris[i] == 0 for i in range(54) if i not in CENTER_SLOTS
    ), 'base_pair disturbed non-center orientation!'
    cpair = st_pair.center_orientations()
    nonzero = [(FACE_ORDER[i], cpair[i]) for i in range(6) if cpair[i] != 0]
    assert len(nonzero) == 2 and sorted(v for _, v in nonzero) == [1, 3], (
        f'Unexpected base_pair center effect: {cpair}'
    )

    single_180: Dict[str, List[str]] = {}
    pair_90: Dict[Tuple[str, str], List[str]] = {}

    for rot in _CUBE_ROTATIONS_24:
        # Single 180
        m180 = _conjugate_moves(base_180, rot)
        s1 = SupercubeState().apply_moves(m180)
        cs1 = s1.center_orientations()
        nz1 = [FACE_ORDER[i] for i in range(6) if cs1[i] == 2]
        if len(nz1) == 1 and nz1[0] not in single_180:
            single_180[nz1[0]] = m180

        # Pair (+1, +3)
        mp = _conjugate_moves(base_pair, rot)
        sp = SupercubeState().apply_moves(mp)
        csp = sp.center_orientations()
        f_plus = [FACE_ORDER[i] for i in range(6) if csp[i] == 1]
        f_minus = [FACE_ORDER[i] for i in range(6) if csp[i] == 3]
        if len(f_plus) == 1 and len(f_minus) == 1:
            key = (f_plus[0], f_minus[0])
            if key not in pair_90:
                pair_90[key] = mp

    # Also synthesize opposite-face pairs (e.g., U+90, D-90) via 2 adjacent macros
    # (U+1, F-1) + (F+1, D-1) = (U+1, D-1)
    for f1 in FACE_ORDER:
        for f2 in FACE_ORDER:
            if f1 == f2 or (f1, f2) in pair_90:
                continue
            for mid in FACE_ORDER:
                if (f1, mid) in pair_90 and (mid, f2) in pair_90:
                    comb = simplify_moves(pair_90[(f1, mid)] + pair_90[(mid, f2)])
                    sc = SupercubeState().apply_moves(comb)
                    assert sc.tile_ids == list(range(54))
                    csc = sc.center_orientations()
                    assert csc[FACE_TO_IDX[f1]] == 1 and csc[FACE_TO_IDX[f2]] == 3
                    assert sum(1 for v in csc if v != 0) == 2
                    pair_90[(f1, f2)] = comb
                    break

    assert len(single_180) == 6
    assert len(pair_90) == 30
    return single_180, pair_90


SINGLE_CENTER_180, PAIR_CENTER_90 = _build_verified_center_macros()


def solve_center_orientations(center_oris: Sequence[int]) -> List[str]:
    """
    Given residual center orientations c[0..5] in {0,1,2,3} (with sum(c) % 2 == 0),
    return a pure outer-face move sequence that rotates every center back to 0
    without disturbing any edge or corner.
    Note: if center f currently has ori == c[f], we need to apply delta = (-c[f]) % 4.
    """
    need = [(-int(o)) % 4 for o in center_oris]
    if sum(need) % 2 != 0:
        raise ValueError(f'Impossible Supercube center parity: {center_oris}')

    moves: List[str] = []

    # 1. Pair up odd centers (need in {1, 3}) greedily preferring adjacent pairs
    def odd_faces():
        return [i for i in range(6) if need[i] in (1, 3)]

    while True:
        odds = odd_faces()
        if not odds:
            break
        assert len(odds) >= 2
        # Prefer pairing a need==1 with a need==3 directly
        best_pair = None
        for i in odds:
            for j in odds:
                if i == j:
                    continue
                if need[i] == 1 and need[j] == 3:
                    cand = (i, j)
                    if best_pair is None or len(PAIR_CENTER_90[(FACE_ORDER[i], FACE_ORDER[j])]) < len(
                        PAIR_CENTER_90[(FACE_ORDER[best_pair[0]], FACE_ORDER[best_pair[1]])]
                    ):
                        best_pair = cand
        if best_pair is not None:
            i, j = best_pair
            moves.extend(PAIR_CENTER_90[(FACE_ORDER[i], FACE_ORDER[j])])
            need[i] = (need[i] - 1) % 4
            need[j] = (need[j] - 3) % 4
        else:
            # Both have need==1 or both have need==3 -> apply pair (i:+1, j:-1), turning one into 0 and one into 2
            i, j = odds[0], odds[1]
            if need[i] == 1:
                moves.extend(PAIR_CENTER_90[(FACE_ORDER[i], FACE_ORDER[j])])
                need[i] = (need[i] - 1) % 4
                need[j] = (need[j] - 3) % 4  # 1 - 3 = 2 (mod 4)
            else:
                moves.extend(PAIR_CENTER_90[(FACE_ORDER[j], FACE_ORDER[i])])
                need[j] = (need[j] - 1) % 4  # 3 - 1 = 2 (mod 4)
                need[i] = (need[i] - 3) % 4  # 3 - 3 = 0

    # 2. Fix any remaining 180-degree centers (need == 2)
    for i in range(6):
        if need[i] == 2:
            moves.extend(SINGLE_CENTER_180[FACE_ORDER[i]])
            need[i] = 0

    assert all(x == 0 for x in need)
    return simplify_moves(moves)


def solve_supercube(state: SupercubeState) -> Dict:
    """
    Solve an arbitrary reachable SupercubeState completely (edges, corners, AND
    all 6 center orientations back to 0 deg).
    """
    if state.is_solved():
        return {
            'ok': True,
            'already_solved': True,
            'kociemba_moves': [],
            'center_moves': [],
            'moves': [],
            'steps': [],
            'count': 0,
            'residual_centers': [0] * 6,
        }

    koc_str = state.to_kociemba_string()
    if state.is_standard_solved():
        koc_moves: List[str] = []
    else:
        alg = kociemba.solve(koc_str)
        koc_moves = [m for m in alg.strip().split() if m]

    after_koc = state.apply_moves(koc_moves)
    if after_koc.tile_ids != list(range(54)) or any(
        after_koc.oris[i] != 0 for i in range(54) if i not in CENTER_SLOTS
    ):
        return {
            'ok': False,
            'error': 'Supercube state is inconsistent with Kociemba solution (invalid piece identity/orientation).',
        }

    residual_centers = after_koc.center_orientations()
    if sum(residual_centers) % 2 != 0:
        return {
            'ok': False,
            'error': f'Invalid Supercube center parity: {residual_centers}',
        }

    center_moves = solve_center_orientations(residual_centers)
    all_moves = simplify_moves(koc_moves + center_moves)

    final_state = state.apply_moves(all_moves)
    assert final_state.is_solved(), 'Supercube verification failed!'

    steps = [
        {
            'index': i + 1,
            'notation': m,
            'zh': MOVE_MANUAL_ZH.get(m, m),
            'face': m[0],
            'suffix': m[1:],
        }
        for i, m in enumerate(all_moves)
    ]

    return {
        'ok': True,
        'already_solved': False,
        'kociemba_moves': koc_moves,
        'center_moves': center_moves,
        'moves': all_moves,
        'steps': steps,
        'count': len(all_moves),
        'residual_centers': residual_centers,
    }


def compute_permutation_parity(perm: Sequence[int]) -> int:
    """Return 0 for even permutation, 1 for odd permutation."""
    n = len(perm)
    visited = [False] * n
    parity = 0
    for i in range(n):
        if not visited[i]:
            cycle_len = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                cycle_len += 1
            if cycle_len > 1:
                parity ^= (cycle_len - 1) & 1
    return parity


def render_supercube_patches(
    face_images: Dict[str, np.ndarray],
    state: SupercubeState,
    tile_size: int = 96,
    bezel_px: int = 0,
) -> List[np.ndarray]:
    """
    Render the 54 visible sticker patches P[0..53] (each HxWx3 uint8 RGB) for a
    given SupercubeState and 6 canonical solved face images {'U'..'B'}.

    If bezel_px > 0, simulates physical plastic gap cropping: each sticker only
    shows the inner (tile_size - 2*bezel_px) region resized back to tile_size
    (so `2*bezel_px` of image content is physically missing across every seam!).
    """
    # Slice the 6 solved face images into 54 home tiles (0..53)
    home_tiles: List[np.ndarray] = []
    full_sz = tile_size * 3
    for f in FACE_ORDER:
        img = face_images[f]
        if img.shape[0] != full_sz or img.shape[1] != full_sz:
            import cv2
            img = cv2.resize(img, (full_sz, full_sz), interpolation=cv2.INTER_AREA)
        for r in range(3):
            for c in range(3):
                tile = img[r * tile_size:(r + 1) * tile_size, c * tile_size:(c + 1) * tile_size]
                if bezel_px > 0:
                    import cv2
                    inner = tile[bezel_px:tile_size - bezel_px, bezel_px:tile_size - bezel_px]
                    tile = cv2.resize(inner, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
                home_tiles.append(tile.copy())

    patches: List[np.ndarray] = []
    for slot in range(54):
        tid = state.tile_ids[slot]
        ori = state.oris[slot] % 4
        tile = home_tiles[tid]
        # ori CW rotations == np.rot90(..., k=-ori)
        if ori != 0:
            tile = np.ascontiguousarray(np.rot90(tile, k=-ori))
        patches.append(tile)
    return patches


if __name__ == '__main__':
    rng = random.Random(42)
    for trial in range(50):
        st, scr = generate_supercube_scramble(20, rng=rng)
        res = solve_supercube(st)
        assert res['ok'], f'Failed on trial {trial}: {res}'
        assert st.apply_moves(res['moves']).is_solved()
    print('Supercube simulator & full solver verified: 50/50 random scrambles 100% solved (including all 6 centers)!')
