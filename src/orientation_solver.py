#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exact 4^6 Face-Orientation Alignment via Geometric CSP + Rubik's Group Theory.

Problem:
  When a user freely scans all 6 faces of a scrambled Rubik's Cube in arbitrary
  order and arbitrary in-plane hand rotations (0 / 90 / 180 / 270 deg), each
  face's 9 colors may be accurate while its 2D rotation relative to the canonical
  URFDLB net is unknown (4^6 = 4,096 combinations).

Method:
  1. Deduplicate rotationally symmetric face grids.
  2. Face-by-face backtracking over (U -> F -> R -> L -> B -> D) with immediate
     pruning on:
       - 12 physical edge color-pair uniqueness (no identical/opposite pairs, no duplicates)
       - 8 physical corner color-triple uniqueness AND 3D clockwise chirality
  3. Exact Rubik's Group Theory verification via `kociemba.solve()` on the handful
     (typically 1) of combinatorial survivors (enforcing corner twist mod 3, edge
     flip mod 2, and permutation parity).
  4. Tie-breaking (if a symmetric pattern admits >1 valid assignment) using the
     optical-flow prior (minimum deviation from rot=0).
"""

import kociemba

from cube_model import FACE_ORDER, SOLVED_STATE
from cube_topology import rotate_grid_3x3

# Canonical 12 edges: (face_a, idx_in_a, face_b, idx_in_b)
_EDGES = [
    ('U', 7, 'F', 1),  # UF
    ('U', 5, 'R', 1),  # UR
    ('U', 1, 'B', 1),  # UB
    ('U', 3, 'L', 1),  # UL
    ('F', 5, 'R', 3),  # FR
    ('F', 3, 'L', 5),  # FL
    ('B', 3, 'R', 5),  # BR
    ('B', 5, 'L', 3),  # BL
    ('D', 1, 'F', 7),  # DF
    ('D', 5, 'R', 7),  # DR
    ('D', 7, 'B', 7),  # DB
    ('D', 3, 'L', 7),  # DL
]

# Canonical 8 corners in CLOCKWISE order when viewed from outside the cube:
# (face_a, idx_a, face_b, idx_b, face_c, idx_c)
_CORNERS = [
    ('U', 8, 'R', 0, 'F', 2),  # UFR
    ('U', 2, 'B', 0, 'R', 2),  # URB
    ('U', 0, 'L', 0, 'B', 2),  # UBL
    ('U', 6, 'F', 0, 'L', 2),  # ULF
    ('D', 2, 'F', 8, 'R', 6),  # DFR
    ('D', 8, 'R', 8, 'B', 6),  # DRB
    ('D', 6, 'B', 8, 'L', 6),  # DBL
    ('D', 0, 'L', 8, 'F', 6),  # DLF
]

# Precompute valid 12 physical edge sets and 8 chiral corner cyclic orientations
_VALID_EDGE_SETS = {frozenset((fa, fb)) for fa, _, fb, _ in _EDGES}

_CORNER_TRIPLE_TO_ID = {}
for _cid, (_fa, _, _fb, _, _fc, _) in enumerate(_CORNERS):
    _CORNER_TRIPLE_TO_ID[(_fa, _fb, _fc)] = _cid
    _CORNER_TRIPLE_TO_ID[(_fb, _fc, _fa)] = _cid
    _CORNER_TRIPLE_TO_ID[(_fc, _fa, _fb)] = _cid


def _build_state54(faces_dict):
    return ''.join(''.join(faces_dict[f]) for f in FACE_ORDER)


def solve_face_orientations(state54, *, include_states=False):
    """
    Given a 54-char URFDLB string where all 6 faces have valid 6x9 colors but
    each face may be rotated by an unknown multiple of 90 degrees, find the
    physically solvable canonical orientation assignment (r_U, r_R, r_F, r_D, r_L, r_B).

    Returns dict:
      {
        'ok': bool,
        'state': aligned 54-char string,
        'rotations': {'U': 0..3, ...},
        'changed_faces': ['R', 'D', ...],
        'num_valid_candidates': int,
        'checked_nodes': int,
      }
    """
    if not isinstance(state54, str) or len(state54) != 54:
        return {'ok': False, 'error': '需要完整的 54 格状态才能进行朝向对齐。'}

    if any(state54.count(f) != 9 for f in FACE_ORDER):
        return {'ok': False, 'error': '6 种颜色必须各恰好 9 格才能进行朝向对齐。'}

    # Extract each face's 9 stickers and precompute its distinct 90-deg rotations
    # Keep smallest rot_k (preferring 0 = optical flow / current orientation) for duplicates
    face_rotations = {}
    for fi, f in enumerate(FACE_ORDER):
        base = list(state54[fi * 9: fi * 9 + 9])
        seen = {}
        options = []
        # Order prefers rot=0 (no change), then 1/3 (90 deg), then 2 (180 deg)
        for rk in (0, 1, 3, 2):
            rotated = tuple(rotate_grid_3x3(base, rk))
            if rotated not in seen:
                seen[rotated] = rk
                options.append((rk, rotated))
        face_rotations[f] = options

    # Backtracking order: U -> F -> R -> L -> B -> D
    # Constraints checked as soon as all participating faces of an edge/corner are assigned
    assign_order = ['U', 'F', 'R', 'L', 'B', 'D']
    placed_rank = {f: i for i, f in enumerate(assign_order)}

    edges_at_step = [[] for _ in range(6)]
    for e in _EDGES:
        step = max(placed_rank[e[0]], placed_rank[e[2]])
        edges_at_step[step].append(e)

    corners_at_step = [[] for _ in range(6)]
    for c in _CORNERS:
        step = max(placed_rank[c[0]], placed_rank[c[2]], placed_rank[c[4]])
        corners_at_step[step].append(c)

    assigned_grid = {}
    assigned_rot = {}
    used_edges = set()
    used_corners = set()
    valid_solutions = []
    stats = {'nodes': 0}

    def backtrack(step):
        if step == 6:
            cand_state = _build_state54(assigned_grid)
            if cand_state == SOLVED_STATE:
                solvable = True
            else:
                try:
                    kociemba.solve(cand_state)
                    solvable = True
                except Exception:
                    solvable = False
            if solvable:
                penalty = sum(1 for r in assigned_rot.values() if r != 0)
                valid_solutions.append((penalty, cand_state, dict(assigned_rot)))
            return

        f = assign_order[step]
        step_edges = edges_at_step[step]
        step_corners = corners_at_step[step]

        for rk, grid in face_rotations[f]:
            stats['nodes'] += 1
            assigned_grid[f] = grid
            assigned_rot[f] = rk

            added_edges = []
            ok = True
            for fa, ia, fb, ib in step_edges:
                pair = frozenset((assigned_grid[fa][ia], assigned_grid[fb][ib]))
                if pair not in _VALID_EDGE_SETS or pair in used_edges:
                    ok = False
                    break
                used_edges.add(pair)
                added_edges.append(pair)

            added_corners = []
            if ok:
                for fa, ia, fb, ib, fc, ic in step_corners:
                    triple = (assigned_grid[fa][ia], assigned_grid[fb][ib], assigned_grid[fc][ic])
                    cid = _CORNER_TRIPLE_TO_ID.get(triple)
                    if cid is None or cid in used_corners:
                        ok = False
                        break
                    used_corners.add(cid)
                    added_corners.append(cid)

            if ok:
                backtrack(step + 1)

            for p in added_edges:
                used_edges.remove(p)
            for cid in added_corners:
                used_corners.remove(cid)

    backtrack(0)

    if not valid_solutions:
        return {
            'ok': False,
            'error': '在全部 4⁶ = 4096 种各面旋转组合中均未找到物理可解的魔方状态（说明存在色块识别错误，请检查并点击修正色块）。',
            'num_valid_candidates': 0,
            'checked_nodes': stats['nodes'],
        }

    # Pick the valid orientation with minimal changes relative to current/optical-flow prior
    valid_solutions.sort(key=lambda item: item[0])
    _, best_state, best_rots = valid_solutions[0]
    changed = [f for f in FACE_ORDER if best_rots[f] != 0]

    return {
        'ok': True,
        'state': best_state,
        'rotations': best_rots,
        'changed_faces': changed,
        'num_valid_candidates': len(valid_solutions),
        **({'states': [entry[1] for entry in valid_solutions]} if include_states else {}),
        'checked_nodes': stats['nodes'],
    }
