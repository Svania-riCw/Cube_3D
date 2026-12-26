#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D Rigid-Body Rubik's Cube Face Topology & Relative Orientation Inference.

Given ANY two adjacent faces (prev_face -> new_face) and the 2D optical flow
direction in which prev_face slid out of the camera view (LEFT, RIGHT, UP, DOWN),
this module uniquely determines the exact 3D camera-up vector and the 90-degree
grid rotation required to align both faces into canonical URFDLB orientation.
"""

# Canonical outward face normals in right-handed cube space (+X=R, +Y=U, +Z=F)
FACE_NORMALS = {
    'U': (0,  1,  0),
    'D': (0, -1,  0),
    'R': (1,  0,  0),
    'L': (-1, 0,  0),
    'F': (0,  0,  1),
    'B': (0,  0, -1),
}

# Canonical Row-0 ("UP") direction for each face in standard URFDLB net
CANON_UP = {
    'F': (0,  1,  0),  # U
    'R': (0,  1,  0),  # U
    'B': (0,  1,  0),  # U
    'L': (0,  1,  0),  # U
    'U': (0,  0, -1),  # B
    'D': (0,  0,  1),  # F
}


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _neg(v):
    return (-v[0], -v[1], -v[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def are_adjacent(face_a, face_b):
    if face_a not in FACE_NORMALS or face_b not in FACE_NORMALS:
        return False
    return _dot(FACE_NORMALS[face_a], FACE_NORMALS[face_b]) == 0


def cam_up_to_rot_cw90(face, cam_up):
    """
    Given a face currently facing the camera and the 3D vector pointing toward
    Row-0 (TOP) of the camera image (`cam_up`), return `rot_cw_90` in {0, 1, 2, 3}:
    the number of 90-degree CLOCKWISE rotations to apply to the captured 3x3 image
    so it matches the canonical URFDLB face orientation.
    """
    n = FACE_NORMALS[face]
    u_canon = CANON_UP[face]
    r_canon = _cross(u_canon, n)

    if cam_up == u_canon:
        return 0
    if cam_up == r_canon:
        return 1
    if cam_up == _neg(u_canon):
        return 2
    if cam_up == _neg(r_canon):
        return 3
    raise ValueError(f'Invalid cam_up {cam_up} for face {face}')


def rotate_grid_3x3(items, rot_cw_90):
    """Rotate a 9-element 3x3 list clockwise by rot_cw_90 * 90 degrees."""
    k = rot_cw_90 % 4
    grid = list(items)
    for _ in range(k):
        # (r, c) -> (c, 2 - r), so new[r][c] = old[2 - c][r]
        nxt = [None] * 9
        for r in range(3):
            for c in range(3):
                nxt[r * 3 + c] = grid[(2 - c) * 3 + r]
        grid = nxt
    return grid


def infer_transition_orientations(prev_face, new_face, flow_dir):
    """
    Infer exact canonical rotations for BOTH prev_face and new_face when the user
    rotates the cube from adjacent prev_face -> new_face with observed optical flow
    direction `flow_dir` in {'LEFT', 'RIGHT', 'UP', 'DOWN'}.

    Meaning of `flow_dir`:
      - 'LEFT' : prev_face slid LEFT out of frame (new_face entered from RIGHT)
      - 'RIGHT': prev_face slid RIGHT out of frame (new_face entered from LEFT)
      - 'UP'   : prev_face slid UP out of frame (new_face entered from BOTTOM)
      - 'DOWN' : prev_face slid DOWN out of frame (new_face entered from TOP)

    Returns dict:
      {
        'ok': True,
        'prev_cam_up': (x, y, z),
        'new_cam_up': (x, y, z),
        'prev_rot_cw90': 0..3,
        'new_rot_cw90': 0..3,
      }
    """
    if not are_adjacent(prev_face, new_face):
        return {
            'ok': False,
            'error': f'{prev_face} 与 {new_face} 不是相邻面（请逐次旋转 90° 展示相邻面）',
        }

    n_a = FACE_NORMALS[prev_face]
    n_b = FACE_NORMALS[new_face]

    if flow_dir == 'LEFT':
        # Looking at new_face B: prev_face A is on camera-LEFT -> cam_right = -n_a
        # Right-handed (cam_right, cam_up, n_b): cam_up = n_b x cam_right = n_a x n_b
        new_up = _cross(n_a, n_b)
        prev_up = new_up  # Horizontal turn preserves vertical up vector!
    elif flow_dir == 'RIGHT':
        # Looking at new_face B: prev_face A is on camera-RIGHT -> cam_right = +n_a
        new_up = _cross(n_b, n_a)
        prev_up = new_up  # Horizontal turn preserves vertical up vector!
    elif flow_dir == 'UP':
        # prev_face A slid UP -> looking at B, A is at camera-TOP
        # Looking at A before turning up: B was at camera-BOTTOM -> prev_up = -n_b
        new_up = n_a
        prev_up = _neg(n_b)
    elif flow_dir == 'DOWN':
        # prev_face A slid DOWN -> looking at B, A is at camera-BOTTOM -> new_up = -n_a
        # Looking at A before turning down: B was at camera-TOP -> prev_up = +n_b
        new_up = _neg(n_a)
        prev_up = n_b
    else:
        return {'ok': False, 'error': f'未知光流方向: {flow_dir}'}

    return {
        'ok': True,
        'prev_cam_up': prev_up,
        'new_cam_up': new_up,
        'prev_rot_cw90': cam_up_to_rot_cw90(prev_face, prev_up),
        'new_rot_cw90': cam_up_to_rot_cw90(new_face, new_up),
    }


def classify_flow_direction(dx, dy, min_mag=18.0):
    """Convert accumulated optical flow displacement (dx, dy) into a cardinal direction."""
    if abs(dx) < min_mag and abs(dy) < min_mag:
        return None
    if abs(dx) >= abs(dy):
        return 'RIGHT' if dx > 0 else 'LEFT'
    return 'DOWN' if dy > 0 else 'UP'
