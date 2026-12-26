#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mathematical 3x3x3 Rubik's Cube model, validation, scrambling, and Kociemba solver."""

import random
import kociemba

FACE_ORDER = ['U', 'R', 'F', 'D', 'L', 'B']
SOLVED_STATE = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB'

FACE_TO_COLOR = {
    'U': 'white',
    'R': 'red',
    'F': 'green',
    'D': 'yellow',
    'L': 'orange',
    'B': 'blue',
}

COLOR_TO_FACE = {v: k for k, v in FACE_TO_COLOR.items()}

FACE_NAME_ZH = {
    'U': '白色 (顶面 U)',
    'R': '红色 (右面 R)',
    'F': '绿色 (前面 F)',
    'D': '黄色 (底面 D)',
    'L': '橙色 (左面 L)',
    'B': '蓝色 (背面 B)',
}

COLOR_NAME_ZH = {
    'U': '白色',
    'R': '红色',
    'F': '绿色',
    'D': '黄色',
    'L': '橙色',
    'B': '蓝色',
}

MOVE_MANUAL_ZH = {
    "U":  "顶层顺时针旋转 90°（向左转）",
    "U'": "顶层逆时针旋转 90°（向右转）",
    "U2": "顶层旋转 180°",
    "D":  "底层顺时针旋转 90°（向右转）",
    "D'": "底层逆时针旋转 90°（向左转）",
    "D2": "底层旋转 180°",
    "R":  "右侧面顺时针旋转 90°（向上/向后转）",
    "R'": "右侧面逆时针旋转 90°（向下/向前转）",
    "R2": "右侧面旋转 180°",
    "L":  "左侧面顺时针旋转 90°（向下/向前转）",
    "L'": "左侧面逆时针旋转 90°（向上/向后转）",
    "L2": "左侧面旋转 180°",
    "F":  "前面顺时针旋转 90°（向右转）",
    "F'": "前面逆时针旋转 90°（向左转）",
    "F2": "前面旋转 180°",
    "B":  "背面顺时针旋转 90°（从正面看向左转）",
    "B'": "背面逆时针旋转 90°（从正面看向右转）",
    "B2": "背面旋转 180°",
}


def _build_facelet_coords():
    """
    Map each of the 54 URFDLB facelet indices to its 3D (x, y, z, nx, ny, nz).
    Coordinate system (right-handed, matching Three.js):
      +X = Right (R), -X = Left (L)
      +Y = Up (U),    -Y = Down (D)
      +Z = Front (F), -Z = Back (B)
    """
    idx_to_coord = []
    coord_to_idx = {}

    def add(x, y, z, nx, ny, nz):
        idx = len(idx_to_coord)
        key = (x, y, z, nx, ny, nz)
        idx_to_coord.append(key)
        coord_to_idx[key] = idx

    # U (0..8): y=+1, row z=-1..+1, col x=-1..+1
    for z in (-1, 0, 1):
        for x in (-1, 0, 1):
            add(x, 1, z, 0, 1, 0)
    # R (9..17): x=+1, row y=+1..-1, col z=+1..-1
    for y in (1, 0, -1):
        for z in (1, 0, -1):
            add(1, y, z, 1, 0, 0)
    # F (18..26): z=+1, row y=+1..-1, col x=-1..+1
    for y in (1, 0, -1):
        for x in (-1, 0, 1):
            add(x, y, 1, 0, 0, 1)
    # D (27..35): y=-1, row z=+1..-1, col x=-1..+1
    for z in (1, 0, -1):
        for x in (-1, 0, 1):
            add(x, -1, z, 0, -1, 0)
    # L (36..44): x=-1, row y=+1..-1, col z=-1..+1
    for y in (1, 0, -1):
        for z in (-1, 0, 1):
            add(-1, y, z, -1, 0, 0)
    # B (45..53): z=-1, row y=+1..-1, col x=+1..-1
    for y in (1, 0, -1):
        for x in (1, 0, -1):
            add(x, y, -1, 0, 0, -1)

    return idx_to_coord, coord_to_idx


_IDX_TO_COORD, _COORD_TO_IDX = _build_facelet_coords()


def _rot_vec(x, y, z, axis, angle_deg):
    """Exact 90-degree integer rotation in right-handed 3D space."""
    steps = (angle_deg // 90) % 4
    for _ in range(steps):
        if axis == 'x':
            x, y, z = x, -z, y
        elif axis == 'y':
            x, y, z = z, y, -x
        elif axis == 'z':
            x, y, z = -y, x, z
    return x, y, z


# Clockwise (+1 turn) rotation definition matching Three.js right-handed axes:
# (axis, layer_coord, cw_angle_deg)
_FACE_ROTATION = {
    'U': ('y',  1, -90),
    'D': ('y', -1,  90),
    'R': ('x',  1, -90),
    'L': ('x', -1,  90),
    'F': ('z',  1, -90),
    'B': ('z', -1,  90),
}


def apply_move(state, move):
    """Apply a single Singmaster move (e.g. R, U', F2) to a 54-char state."""
    move = move.strip()
    if not move:
        return state
    face = move[0]
    suffix = move[1:]
    if face not in _FACE_ROTATION:
        raise ValueError(f'Unknown move: {move}')

    axis, layer, cw_angle = _FACE_ROTATION[face]
    if suffix == '':
        angle = cw_angle
    elif suffix == "'":
        angle = -cw_angle
    elif suffix == '2':
        angle = 180
    else:
        raise ValueError(f'Unknown move suffix: {move}')

    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    new_state = list(state)

    for src_idx, (x, y, z, nx, ny, nz) in enumerate(_IDX_TO_COORD):
        pos = (x, y, z)
        if pos[axis_idx] == layer:
            rx, ry, rz = _rot_vec(x, y, z, axis, angle)
            rnx, rny, rnz = _rot_vec(nx, ny, nz, axis, angle)
            dst_idx = _COORD_TO_IDX[(rx, ry, rz, rnx, rny, rnz)]
            new_state[dst_idx] = state[src_idx]

    return ''.join(new_state)


def apply_moves(state, moves):
    """Apply a list or space-separated string of moves to a 54-char state."""
    if isinstance(moves, str):
        moves = [m for m in moves.strip().split() if m]
    cur = state
    for m in moves:
        cur = apply_move(cur, m)
    return cur


def generate_scramble(length=20):
    """Generate a valid random scramble and return (state54, moves_list)."""
    faces = FACE_ORDER
    suffixes = ['', "'", '2']
    opposite = {'U': 'D', 'D': 'U', 'L': 'R', 'R': 'L', 'F': 'B', 'B': 'F'}
    moves = []
    last_face = None
    second_last_face = None

    while len(moves) < length:
        f = random.choice(faces)
        if f == last_face:
            continue
        if second_last_face == f and last_face == opposite[f]:
            continue
        moves.append(f + random.choice(suffixes))
        second_last_face = last_face
        last_face = f

    state = apply_moves(SOLVED_STATE, moves)
    return state, moves


def validate_and_solve(state):
    """
    Validate a 54-char URFDLB cube state and solve with Kociemba.
    Returns a dict with ok, moves, steps, already_solved, error, color_counts.
    """
    if not isinstance(state, str) or len(state) != 54:
        return {
            'ok': False,
            'error': '魔方状态必须包含全部 6 个面共 54 个色块。',
            'color_counts': {},
        }

    counts = {f: state.count(f) for f in FACE_ORDER}
    invalid_chars = set(state) - set(FACE_ORDER)
    if invalid_chars:
        missing = sum(1 for c in state if c not in FACE_ORDER)
        return {
            'ok': False,
            'error': f'还有 {missing} 个色块未扫描或未填色，请完成 6 面扫描或在 3D 魔方上补齐。',
            'color_counts': counts,
        }

    # Check center stickers match URFDLB orientation
    expected_centers = [(4, 'U'), (13, 'R'), (22, 'F'), (31, 'D'), (40, 'L'), (49, 'B')]
    bad_centers = []
    for idx, expected in expected_centers:
        if state[idx] != expected:
            bad_centers.append(f'{FACE_NAME_ZH[expected]}中心块当前为{COLOR_NAME_ZH.get(state[idx], state[idx])}')
    if bad_centers:
        return {
            'ok': False,
            'error': '中心块颜色位置不对：' + '；'.join(bad_centers),
            'color_counts': counts,
        }

    # Check each color appears exactly 9 times
    diffs = []
    for f in FACE_ORDER:
        if counts[f] != 9:
            delta = counts[f] - 9
            if delta > 0:
                diffs.append(f'{COLOR_NAME_ZH[f]}多 {delta} 格({counts[f]}/9)')
            else:
                diffs.append(f'{COLOR_NAME_ZH[f]}少 {-delta} 格({counts[f]}/9)')
    if diffs:
        return {
            'ok': False,
            'error': '颜色数量不匹配：' + '、'.join(diffs) + '。可在右侧 3D 魔方或展开图上直接点击修正！',
            'color_counts': counts,
        }

    if state == SOLVED_STATE:
        return {
            'ok': True,
            'already_solved': True,
            'algorithm': '',
            'moves': [],
            'steps': [],
            'count': 0,
            'color_counts': counts,
        }

    try:
        algorithm = kociemba.solve(state)
    except Exception:
        return {
            'ok': False,
            'error': (
                '当前魔方状态在物理上无解（可能是扫描某面时旋转朝向错了，或有两个同色角/棱块填错）。'
                '请核对右侧 3D 魔方上的色块，点击修正后重试。'
            ),
            'color_counts': counts,
        }

    moves = [m for m in algorithm.strip().split() if m]
    steps = [
        {
            'index': i + 1,
            'notation': m,
            'zh': MOVE_MANUAL_ZH.get(m, m),
            'face': m[0],
            'suffix': m[1:],
        }
        for i, m in enumerate(moves)
    ]

    return {
        'ok': True,
        'already_solved': False,
        'algorithm': algorithm,
        'moves': moves,
        'steps': steps,
        'count': len(moves),
        'color_counts': counts,
    }
