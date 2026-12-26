#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Human-friendly 7-Stage Layer-by-Layer (层先法 / LBL) 3x3x3 Rubik's Cube Solver.

Orientation matches Qbr / Cube 3D viewer (no whole-cube flips required):
  U = White (Top / 顶层)
  D = Yellow (Bottom / 底层)
  F = Green (Front / 前面)
  R = Red (Right / 右面)
  B = Blue (Back / 背面)
  L = Orange (Left / 左面)

Stages:
  1. 底层十字 (Yellow Cross on D)
  2. 底层角块归位 (Bottom Layer Corners on D)
  3. 中层棱块归位 (Middle Layer Edges)
  4. 顶层十字 (White Cross on U - OLL Edges)
  5. 顶层翻色 (Full White Top on U - Sune / 小鱼公式)
  6. 顶层角块归位 (Permute Top Corners)
  7. 顶层棱块归位 (Permute Top Edges - 三棱换)
"""

from cube_model import (
    FACE_ORDER,
    MOVE_MANUAL_ZH,
    SOLVED_STATE,
    apply_move,
    validate_and_solve,
)

# Y-axis rotation mapping for front index k in {0:F, 1:R, 2:B, 3:L}
SIDE_FACES = ['F', 'R', 'B', 'L']
_Y_ROT_MAPS = [
    {'U': 'U', 'D': 'D', 'F': 'F', 'R': 'R', 'B': 'B', 'L': 'L'},
    {'U': 'U', 'D': 'D', 'F': 'R', 'R': 'B', 'B': 'L', 'L': 'F'},
    {'U': 'U', 'D': 'D', 'F': 'B', 'R': 'L', 'B': 'F', 'L': 'R'},
    {'U': 'U', 'D': 'D', 'F': 'L', 'R': 'F', 'B': 'R', 'L': 'B'},
]

# Edge slots: name -> (idx_a, idx_b, face_a, face_b)
EDGE_SLOTS = {
    'UF': (7, 19, 'U', 'F'),
    'UR': (5, 10, 'U', 'R'),
    'UB': (1, 46, 'U', 'B'),
    'UL': (3, 37, 'U', 'L'),
    'DF': (28, 25, 'D', 'F'),
    'DR': (32, 16, 'D', 'R'),
    'DB': (34, 52, 'D', 'B'),
    'DL': (30, 43, 'D', 'L'),
    'FR': (23, 12, 'F', 'R'),
    'RB': (14, 48, 'R', 'B'),
    'BL': (50, 39, 'B', 'L'),
    'LF': (41, 21, 'L', 'F'),
}

# Corner slots: name -> (idx_a, idx_b, idx_c, face_a, face_b, face_c)
CORNER_SLOTS = {
    'UFR': (8, 20, 9,  'U', 'F', 'R'),
    'URB': (2, 11, 45, 'U', 'R', 'B'),
    'UBL': (0, 47, 36, 'U', 'B', 'L'),
    'ULF': (6, 38, 18, 'U', 'L', 'F'),
    'DFR': (29, 26, 15, 'D', 'F', 'R'),
    'DRB': (35, 17, 51, 'D', 'R', 'B'),
    'DBL': (33, 53, 42, 'D', 'B', 'L'),
    'DLF': (27, 44, 24, 'D', 'L', 'F'),
}

U_EDGE_ORDER = ['UF', 'UR', 'UB', 'UL']
D_EDGE_ORDER = ['DF', 'DR', 'DB', 'DL']
MID_EDGE_ORDER = ['FR', 'RB', 'BL', 'LF']
U_CORNER_ORDER = ['UFR', 'URB', 'UBL', 'ULF']
D_CORNER_ORDER = ['DFR', 'DRB', 'DBL', 'DLF']


def _rotate_move(move, k):
    mapping = _Y_ROT_MAPS[k % 4]
    return mapping[move[0]] + move[1:]


def _rotate_seq(seq, k):
    if isinstance(seq, str):
        seq = [m for m in seq.strip().split() if m]
    return [_rotate_move(m, k) for m in seq]


def _simplify_moves(moves):
    """Cancel redundant consecutive moves on the same face (e.g. U + U' -> [], U + U -> U2)."""
    power_map = {'': 1, '2': 2, "'": 3}
    suffix_map = {1: '', 2: '2', 3: "'"}
    stack = []
    for m in moves:
        face = m[0]
        p = power_map[m[1:]]
        if stack and stack[-1][0] == face:
            combined = (stack[-1][1] + p) % 4
            if combined == 0:
                stack.pop()
            else:
                stack[-1] = (face, combined)
        else:
            stack.append((face, p))
    return [face + suffix_map[p] for face, p in stack]


class _LBLContext:
    def __init__(self, state):
        self.state = state
        self.stages = []
        self._cur_moves = []

    def begin_stage(self, stage_id, title, tip):
        self._cur_moves = []
        self._cur_meta = (stage_id, title, tip)

    def end_stage(self):
        stage_id, title, tip = self._cur_meta
        simplified = _simplify_moves(self._cur_moves)
        self.stages.append({
            'id': stage_id,
            'title': title,
            'tip': tip,
            'moves': simplified,
        })

    def do(self, seq, k=0):
        moves = _rotate_seq(seq, k)
        for m in moves:
            self.state = apply_move(self.state, m)
            self._cur_moves.append(m)

    def find_edge(self, c1, c2):
        target = {c1, c2}
        for name, (ia, ib, fa, fb) in EDGE_SLOTS.items():
            va, vb = self.state[ia], self.state[ib]
            if {va, vb} == target:
                return name, {fa: va, fb: vb}
        raise ValueError(f'Edge ({c1}, {c2}) not found')

    def find_corner(self, c1, c2, c3):
        target = {c1, c2, c3}
        for name, (ia, ib, ic, fa, fb, fc) in CORNER_SLOTS.items():
            va, vb, vc = self.state[ia], self.state[ib], self.state[ic]
            if {va, vb, vc} == target:
                return name, {fa: va, fb: vb, fc: vc}
        raise ValueError(f'Corner ({c1}, {c2}, {c3}) not found')

    def align_u(self, from_k, to_k):
        """Rotate U layer so position at side from_k moves to side to_k."""
        # Note: U moves F(0)->L(3)->B(2)->R(1)->F(0), i.e., -1 mod 4
        # So U' moves F(0)->R(1)->B(2)->L(3), i.e., +1 mod 4
        diff = (to_k - from_k) % 4
        if diff == 1:
            self.do("U'")
        elif diff == 2:
            self.do("U2")
        elif diff == 3:
            self.do("U")


def _stage1_bottom_cross(ctx):
    ctx.begin_stage(
        1,
        '底层十字',
        '先在底面（黄色）拼出十字，并使 4 条黄棱的侧面颜色对齐各面中心块。'
    )
    for k, side in enumerate(SIDE_FACES):
        target_slot = D_EDGE_ORDER[k]
        slot, colors = ctx.find_edge('D', side)
        if slot == target_slot and colors['D'] == 'D' and colors[side] == side:
            continue

        # Step A: If edge is in D layer, lift it to U without disturbing already-solved edges
        if slot in D_EDGE_ORDER:
            m = D_EDGE_ORDER.index(slot)
            ctx.do('F2', k=m)
            slot, colors = ctx.find_edge('D', side)

        # Step B: If edge is in middle layer, lift to U and restore the side face
        if slot in MID_EDGE_ORDER:
            m = MID_EDGE_ORDER.index(slot)
            # FR(m=0): R lifts FR -> UR, U moves it away, R' restores DR
            ctx.do("R U R'", k=m)
            slot, colors = ctx.find_edge('D', side)

        # Step C: Edge is now guaranteed in U layer; align above target side k
        u_idx = U_EDGE_ORDER.index(slot)
        ctx.align_u(u_idx, k)
        slot, colors = ctx.find_edge('D', side)

        if colors['U'] == 'D':
            ctx.do('F2', k=k)
        else:
            # Flipped edge at UF(k): U' R' F R drops it cleanly while preserving other D edges
            ctx.do("U' R' F R", k=k)
    ctx.end_stage()


def _stage2_bottom_corners(ctx):
    ctx.begin_stage(
        2,
        '底层角块',
        '用经典「上勾下回」思路把 4 个黄色角块送入底层，复原整个第一层。'
    )
    for k in range(4):
        f_col = SIDE_FACES[k]
        r_col = SIDE_FACES[(k + 1) % 4]
        target_slot = D_CORNER_ORDER[k]

        slot, colors = ctx.find_corner('D', f_col, r_col)
        if slot == target_slot and colors['D'] == 'D' and colors[f_col] == f_col:
            continue

        # If stuck in any D corner slot, pop it out to U layer cleanly
        if slot in D_CORNER_ORDER:
            m = D_CORNER_ORDER.index(slot)
            ctx.do("R U R' U'", k=m)
            slot, colors = ctx.find_corner('D', f_col, r_col)

        # Align above target corner k (UFR_k)
        u_idx = U_CORNER_ORDER.index(slot)
        ctx.align_u(u_idx, k)
        slot, colors = ctx.find_corner('D', f_col, r_col)

        if colors[r_col] == 'D':
            ctx.do("R U R'", k=k)
        elif colors[f_col] == 'D':
            ctx.do("U R U' R'", k=k)
        else:
            # D facing U
            ctx.do("R U2 R' U' R U R'", k=k)
    ctx.end_stage()


def _stage3_middle_edges(ctx):
    ctx.begin_stage(
        3,
        '中层棱块',
        '用左右对称的「远离→上→回→下→转前入槽」公式，把 4 条中层棱块归位，完成前两层。'
    )
    for k in range(4):
        f_col = SIDE_FACES[k]
        r_col = SIDE_FACES[(k + 1) % 4]
        target_slot = MID_EDGE_ORDER[k]

        slot, colors = ctx.find_edge(f_col, r_col)
        if slot == target_slot and colors[f_col] == f_col and colors[r_col] == r_col:
            continue

        # If stuck in any middle slot, pop it up to U layer
        if slot in MID_EDGE_ORDER:
            m = MID_EDGE_ORDER.index(slot)
            ctx.do("U R U' R' U' F' U F", k=m)
            slot, colors = ctx.find_edge(f_col, r_col)

        # Now in U layer
        u_idx = U_EDGE_ORDER.index(slot)
        side_of_u = SIDE_FACES[u_idx]
        if colors[side_of_u] == f_col:
            # Align to front face k, insert right into FR_k
            ctx.align_u(u_idx, k)
            ctx.do("U R U' R' U' F' U F", k=k)
        else:
            # Align to right face (k+1), insert left into FR_k
            ctx.align_u(u_idx, (k + 1) % 4)
            ctx.do("U' F' U F U R U' R'", k=k)
    ctx.end_stage()


def _stage4_top_cross(ctx):
    ctx.begin_stage(
        4,
        '顶层十字',
        '反复使用经典公式 F R U R\' U\' F\'，按「点 → 拐角(左上) → 一字(水平) → 十字」拼出白色顶层十字。'
    )
    for _ in range(6):
        s = ctx.state
        # U1=UB, U3=UL, U5=UR, U7=UF
        ub, ul, ur, uf = s[1] == 'U', s[3] == 'U', s[5] == 'U', s[7] == 'U'
        count = ub + ul + ur + uf
        if count == 4:
            break
        if count == 0:
            ctx.do("F R U R' U' F'")
        elif count == 2:
            if ul and ur:
                # Horizontal line -> one shot to cross
                ctx.do("F R U R' U' F'")
            elif ub and uf:
                # Vertical line -> turn U to make horizontal
                ctx.do("U F R U R' U' F'")
            else:
                # L-shape: rotate U until Back(UB) and Left(UL) are white
                if ub and ul:
                    pass
                elif ul and uf:
                    ctx.do("U")
                elif uf and ur:
                    ctx.do("U2")
                elif ur and ub:
                    ctx.do("U'")
                ctx.do("F R U R' U' F'")
    ctx.end_stage()


def _stage5_top_face(ctx):
    ctx.begin_stage(
        5,
        '顶层翻色',
        '使用经典右手「小鱼公式」R U R\' U R U2 R\'（鱼头朝左下角），把顶层 9 格全部翻成白色。'
    )
    for _ in range(10):
        s = ctx.state
        # Corners on U: U0=UBL, U2=URB, U6=ULF, U8=UFR
        u_corners = [s[6] == 'U', s[8] == 'U', s[2] == 'U', s[0] == 'U']  # [ULF, UFR, URB, UBL]
        count = sum(u_corners)
        if count == 4:
            break
        if count == 1:
            # Put single white corner at ULF (index 0)
            pos = u_corners.index(True)
            if pos == 1:    # UFR -> ULF via U
                ctx.do("U")
            elif pos == 2:  # URB -> ULF via U2
                ctx.do("U2")
            elif pos == 3:  # UBL -> ULF via U'
                ctx.do("U'")
            ctx.do("R U R' U R U2 R'")
        elif count == 0:
            # Rotate U until ULF's Left sticker (L2=38) is U (white)
            for _ in range(4):
                if ctx.state[38] == 'U':
                    break
                ctx.do("U")
            ctx.do("R U R' U R U2 R'")
        else:
            # count == 2: Rotate U until ULF's Front sticker (F0=18) is U (white)
            for _ in range(4):
                if ctx.state[18] == 'U':
                    break
                ctx.do("U")
            ctx.do("R U R' U R U2 R'")
    ctx.end_stage()


def _stage6_top_corners(ctx):
    ctx.begin_stage(
        6,
        '顶层角块归位',
        '寻找同色「车灯」角块放于左侧，用换角公式 R U R\' U\' R\' F R2 U\' R\' U\' R U R\' F\' 让四角全部对齐。'
    )
    # T-perm swaps UFR <-> UBR (right two corners) while preserving UFL & UBL (left two corners)
    T_PERM = "R U R' U' R' F R2 U' R' U' R U R' F'"

    def find_headlights(state):
        # Returns list of side indices k in 0..3 (F,R,B,L) whose top two corners match
        pairs = [
            (18, 20),  # F: F0, F2
            (9, 11),   # R: R0, R2
            (45, 47),  # B: B0, B2
            (36, 38),  # L: L0, L2
        ]
        return [k for k, (a, b) in enumerate(pairs) if state[a] == state[b]]

    for _ in range(3):
        hl = find_headlights(ctx.state)
        if len(hl) == 4:
            break
        if len(hl) >= 1:
            # Rotate headlights to Left face (k=3)
            ctx.align_u(hl[0], 3)
        ctx.do(T_PERM)

    # Align U so top corners match their side centers
    for _ in range(4):
        if ctx.state[18] == 'F':
            break
        ctx.do("U")
    ctx.end_stage()


def _stage7_top_edges(ctx):
    ctx.begin_stage(
        7,
        '顶层棱块归位',
        '把已复原的侧面放背面，用「三棱换」公式（R U\' R U R U R U\' R\' U\' R2）完成最后复原！'
    )
    # Keeps UB fixed, 3-cycles UF -> UR -> UL -> UF (or inverse)
    U_PERM_A = "R U' R U R U R U' R' U' R2"
    U_PERM_B = "R2 U R U R' U' R' U' R' U R'"

    edge_checks = [(19, 'F'), (10, 'R'), (46, 'B'), (37, 'L')]

    for _ in range(3):
        solved_sides = [k for k, (idx, col) in enumerate(edge_checks) if ctx.state[idx] == col]
        if len(solved_sides) == 4:
            break
        if len(solved_sides) == 0:
            ctx.do(U_PERM_A)
        else:
            # Put the single solved edge at Back relative to front_k:
            # Back of front_k is (front_k + 2) % 4 == solved_sides[0] -> front_k = (solved + 2) % 4
            front_k = (solved_sides[0] + 2) % 4
            # Check whether U_PERM_A or U_PERM_B solves directly in 1 shot
            test_state = ctx.state
            for m in _rotate_seq(U_PERM_A, front_k):
                test_state = apply_move(test_state, m)
            if test_state == SOLVED_STATE:
                ctx.do(U_PERM_A, k=front_k)
            else:
                ctx.do(U_PERM_B, k=front_k)
    ctx.end_stage()


def solve_lbl(state):
    """
    Validate state and solve using the human-friendly 7-Stage Layer-by-Layer method.
    Returns same base schema as validate_and_solve(), plus structured `stages` and per-step `stage_id/stage_title`.
    """
    # Reuse full physical legality validation (via Kociemba check)
    check = validate_and_solve(state)
    if not check['ok']:
        return check
    if check.get('already_solved'):
        check['method'] = 'lbl'
        check['stages'] = []
        return check

    ctx = _LBLContext(state)
    _stage1_bottom_cross(ctx)
    _stage2_bottom_corners(ctx)
    _stage3_middle_edges(ctx)
    _stage4_top_cross(ctx)
    _stage5_top_face(ctx)
    _stage6_top_corners(ctx)
    _stage7_top_edges(ctx)

    if ctx.state != SOLVED_STATE:
        return {
            'ok': False,
            'error': '层先法求解校验未通过，请切换 Kociemba 模式或反馈当前魔方状态。',
            'color_counts': check['color_counts'],
        }

    all_moves = []
    steps = []
    stages_out = []
    cursor = 0

    for st in ctx.stages:
        start_step = cursor
        for m in st['moves']:
            all_moves.append(m)
            cursor += 1
            steps.append({
                'index': cursor,
                'notation': m,
                'zh': MOVE_MANUAL_ZH.get(m, m),
                'face': m[0],
                'suffix': m[1:],
                'stage_id': st['id'],
                'stage_title': st['title'],
                'stage_tip': st['tip'],
            })
        stages_out.append({
            'id': st['id'],
            'title': st['title'],
            'tip': st['tip'],
            'move_count': len(st['moves']),
            'start_index': start_step,
            'end_index': cursor,
        })

    return {
        'ok': True,
        'method': 'lbl',
        'already_solved': False,
        'algorithm': ' '.join(all_moves),
        'moves': all_moves,
        'steps': steps,
        'stages': stages_out,
        'count': len(all_moves),
        'color_counts': check['color_counts'],
    }
