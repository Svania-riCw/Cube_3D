#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6DoF Camera Pose Estimation (IPPE + Levenberg-Marquardt) + Multi-Face 3D AR Move
Arrow Renderer (works on ANY of the 6 visible faces U/R/F/D/L/B!) + Closed-Loop
Changed-Sticker Visual Step Completion Verification.

Physical cube coordinate system (millimeters, standard 56mm speedcube):
  - Visible face V lies on plane z = 0:
      TL = (-28, -28, 0), TR = (+28, -28, 0), BR = (+28, +28, 0), BL = (-28, +28, 0)
  - Cube body extends into +Z: z in [0, +56]
  - +X = screen right, +Y = screen down, -Z = toward camera
"""

import json
import math
import os
import time
import cv2
import numpy as np

from cube_model import COLOR_NAME_ZH, COLOR_TO_FACE, FACE_ORDER, MOVE_MANUAL_ZH, apply_moves
from cube_topology import CANON_UP, FACE_NORMALS, _cross, _dot

CUBE_HALF_MM = 28.0
CALIB_FILE = os.path.expanduser('~/.config/qbr/camera_calib.json')

FRONT_FACE_3D = np.array([
    [-CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
    [ CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
    [ CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
    [-CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
], dtype=np.float32)

CUBE_VERTS_3D = np.array([
    [-28, -28,  0], [ 28, -28,  0], [ 28,  28,  0], [-28,  28,  0],
    [-28, -28, 56], [ 28, -28, 56], [ 28,  28, 56], [-28,  28, 56],
], dtype=np.float32)

CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

FACE_SLICE_OFFSET = {f: i * 9 for i, f in enumerate(FACE_ORDER)}


def load_camera_intrinsics(frame_w=640, frame_h=480):
    """Load calibrated K & dist from ~/.config/qbr/camera_calib.json or fallback pinhole K."""
    if os.path.exists(CALIB_FILE):
        try:
            data = json.loads(open(CALIB_FILE, 'r').read())
            K = np.array(data['camera_matrix'], dtype=np.float64)
            dist = np.array(data['dist_coeffs'], dtype=np.float64)
            return K, dist, True
        except Exception:
            pass
    f = float(frame_w) * 0.96
    K = np.array([
        [f, 0.0, frame_w / 2.0],
        [0.0, f, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    return K, dist, False


def estimate_cube_pose(quad_2d, K, dist):
    """
    Estimate 6DoF cube pose (rvec, tvec) from 4 ordered visible-face corners
    using IPPE + Levenberg-Marquardt refinement.
    """
    pts2d = np.asarray(quad_2d, dtype=np.float64).reshape(4, 2)
    obj3d = FRONT_FACE_3D.astype(np.float64)

    candidates = []
    try:
        _n, rvecs, tvecs, _errs = cv2.solvePnPGeneric(
            obj3d, pts2d, K, dist, flags=cv2.SOLVEPNP_IPPE
        )
        for rv, tv in zip(rvecs, tvecs):
            if float(tv[2, 0]) <= 10.0:
                continue
            R_cand, _ = cv2.Rodrigues(rv)
            front_n_cam = R_cand @ np.array([0.0, 0.0, -1.0])
            if float(np.dot(front_n_cam, -tv.ravel())) <= 0:
                continue
            proj, _ = cv2.projectPoints(obj3d, rv, tv, K, dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts2d, axis=1)))
            candidates.append((err, rv, tv))
    except Exception:
        pass

    if not candidates:
        ok, rv, tv = cv2.solvePnP(obj3d, pts2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or float(tv[2, 0]) <= 10.0:
            return {'ok': False}
        proj, _ = cv2.projectPoints(obj3d, rv, tv, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts2d, axis=1)))
        candidates.append((err, rv, tv))

    candidates.sort(key=lambda item: item[0])
    _, rvec, tvec = candidates[0]

    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj3d, pts2d, K, dist, rvec, tvec)
    except Exception:
        pass

    proj, _ = cv2.projectPoints(obj3d, rvec, tvec, K, dist)
    reproj_err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts2d, axis=1)))

    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = 0.0

    dist_cm = float(np.linalg.norm(tvec)) / 10.0
    return {
        'ok': True,
        'rvec': rvec,
        'tvec': tvec,
        'R': R,
        'euler_deg': [round(pitch, 1), round(yaw, 1), round(roll, 1)],
        'distance_cm': round(dist_cm, 1),
        'reproj_err_px': round(reproj_err, 2),
    }


def _project_3d(pts3d, rvec, tvec, K, dist):
    arr = np.asarray(pts3d, dtype=np.float32).reshape(-1, 3)
    proj, _ = cv2.projectPoints(arr, rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


def _map_move_to_visible_frame(notation, visible_face='F'):
    """
    Express any Singmaster move `notation` (U/D/L/R/F/B + suffix) in the local
    frame of whichever face `visible_face` is currently facing the camera
    (assuming canonical upright orientation CANON_UP[visible_face]).

    Returns local equivalent move string ('F','B','U','D','R','L' + suffix).
    """
    move_face = notation[0]
    suffix = notation[1:]
    if visible_face not in FACE_NORMALS or move_face not in FACE_NORMALS:
        return notation

    n_v = FACE_NORMALS[visible_face]
    u_v = CANON_UP[visible_face]
    r_v = _cross(u_v, n_v)
    n_m = FACE_NORMALS[move_face]

    dot_out = _dot(n_m, n_v)
    if dot_out == 1:
        local_face = 'F'
    elif dot_out == -1:
        local_face = 'B'
    elif _dot(n_m, u_v) == 1:
        local_face = 'U'
    elif _dot(n_m, u_v) == -1:
        local_face = 'D'
    elif _dot(n_m, r_v) == 1:
        local_face = 'R'
    else:
        local_face = 'L'
    return local_face + suffix


def _generate_move_arrow_paths_3d(notation, visible_face='F', in_plane_rot=0):
    """
    Generate 3D polyline arrow paths for ANY move on ANY visible face V in {U,R,F,D,L,B}
    and ANY 90-deg in-plane grip rotation `in_plane_rot in {0,1,2,3}`.
    """
    from closed_loop_coach import map_global_move_to_local
    local_notation = map_global_move_to_local(notation, visible_face, in_plane_rot)
    face = local_notation[0]
    suffix = local_notation[1:]
    is_double = suffix == '2'
    is_prime = suffix == "'"
    z_front = -5.5
    n_pts = 18

    col = (35, 225, 255) if is_double else (255, 235, 45)
    paths = []

    if face in ('U', 'D'):
        y = -18.7 if face == 'U' else 18.7
        go_left = (face == 'U') ^ is_prime
        x0, x1 = (23.0, -23.0) if go_left else (-23.0, 23.0)
        xs = np.linspace(x0, x1, n_pts)
        zs = z_front - 4.0 * np.sin(np.linspace(0, math.pi, n_pts))
        pts = np.stack([xs, np.full(n_pts, y), zs], axis=1)
        paths.append((pts, col))
        if is_double:
            y2 = y + (5.5 if face == 'U' else -5.5)
            pts2 = np.stack([xs, np.full(n_pts, y2), zs], axis=1)
            paths.append((pts2, (50, 175, 255)))

    elif face in ('R', 'L'):
        x = 18.7 if face == 'R' else -18.7
        go_up = (face == 'R') ^ is_prime
        y0, y1 = (23.0, -23.0) if go_up else (-23.0, 23.0)
        ys = np.linspace(y0, y1, n_pts)
        zs = z_front - 4.0 * np.sin(np.linspace(0, math.pi, n_pts))
        pts = np.stack([np.full(n_pts, x), ys, zs], axis=1)
        paths.append((pts, col))
        if is_double:
            x2 = x + (-5.5 if face == 'R' else 5.5)
            pts2 = np.stack([np.full(n_pts, x2), ys, zs], axis=1)
            paths.append((pts2, (50, 175, 255)))

    elif face == 'F':
        r = 19.5
        if is_double:
            a0, a1 = -150.0, 60.0
        elif not is_prime:
            a0, a1 = -135.0, 15.0
        else:
            a0, a1 = 15.0, -135.0
        angles = np.radians(np.linspace(a0, a1, n_pts))
        pts = np.stack([r * np.cos(angles), r * np.sin(angles), np.full(n_pts, z_front - 1.5)], axis=1)
        paths.append((pts, col))

    elif face == 'B':
        r = 35.0
        if is_double:
            a0, a1 = 20.0, -170.0
        elif not is_prime:
            a0, a1 = -25.0, -155.0
        else:
            a0, a1 = -155.0, -25.0
        angles = np.radians(np.linspace(a0, a1, n_pts))
        pts = np.stack([r * np.cos(angles), r * np.sin(angles), np.full(n_pts, 46.0)], axis=1)
        paths.append((pts, (255, 130, 220)))

    return paths


def draw_ar_overlay(
    vis,
    pose,
    notation,
    step_idx,
    total_steps,
    K,
    dist,
    visible_face='F',
    in_plane_rot=0,
    match_info=None,
    step_completed_flash=False,
    flash_kind='correct',
):
    """
    Draw 3D AR cube wireframe, 3D RGB coordinate triad, animated 3D move arrow
    adapted to whichever face `visible_face` is currently facing the camera, and
    live closed-loop match status.
    """
    if not pose or not pose.get('ok'):
        return vis

    rvec, tvec = pose['rvec'], pose['tvec']

    # 1. Subtle 3D cube depth wireframe
    verts_2d = _project_3d(CUBE_VERTS_3D, rvec, tvec, K, dist).astype(np.int32)
    for i, j in CUBE_EDGES[4:]:
        cv2.line(vis, tuple(verts_2d[i]), tuple(verts_2d[j]), (180, 210, 255), 1, cv2.LINE_AA)

    # 2. 3D RGB coordinate triad at top-left corner
    axis_len = 16.0
    axes_3d = np.array([
        [-28.0, -28.0, 0.0],
        [-28.0 + axis_len, -28.0, 0.0],
        [-28.0, -28.0 + axis_len, 0.0],
        [-28.0, -28.0, -axis_len],
    ], dtype=np.float32)
    ax_2d = _project_3d(axes_3d, rvec, tvec, K, dist).astype(np.int32)
    origin = tuple(ax_2d[0])
    cv2.line(vis, origin, tuple(ax_2d[1]), (45, 55, 245), 2, cv2.LINE_AA)
    cv2.line(vis, origin, tuple(ax_2d[2]), (65, 235, 85), 2, cv2.LINE_AA)
    cv2.line(vis, origin, tuple(ax_2d[3]), (250, 145, 45), 2, cv2.LINE_AA)

    # 3. Animated 3D AR Move Arrow adapted to `visible_face` & `in_plane_rot`
    if notation:
        paths = _generate_move_arrow_paths_3d(notation, visible_face=visible_face, in_plane_rot=in_plane_rot)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 7.5)
        thickness = 5 if pulse > 0.4 else 4

        for pts3d, color in paths:
            pts2d = _project_3d(pts3d, rvec, tvec, K, dist)
            pts_int = pts2d.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts_int], False, (10, 15, 30), thickness + 4, cv2.LINE_AA)
            cv2.polylines(vis, [pts_int], False, color, thickness, cv2.LINE_AA)

            bead_i = int((time.time() * 14.0) % len(pts2d))
            bx, by = int(pts2d[bead_i, 0]), int(pts2d[bead_i, 1])
            cv2.circle(vis, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)

            p_end = pts2d[-1]
            p_prev = pts2d[-3]
            vec = p_end - p_prev
            norm = float(np.linalg.norm(vec))
            if norm > 1e-3:
                u = vec / norm
                perp = np.array([-u[1], u[0]])
                tip = p_end + u * 6.0
                left = p_end - u * 13.0 + perp * 9.0
                right = p_end - u * 13.0 - perp * 9.0
                cv2.fillConvexPoly(vis, np.array([tip, left, right], dtype=np.int32), (10, 15, 30), cv2.LINE_AA)
                tri_inner = np.array(
                    [p_end + u * 3.0, p_end - u * 11.0 + perp * 7.0, p_end - u * 11.0 - perp * 7.0],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(vis, tri_inner, color, cv2.LINE_AA)

        # Floating 3D status tag above cube
        tag_pt = _project_3d([[0.0, -39.0, -4.0]], rvec, tvec, K, dist)[0]
        match_str = ''
        if match_info and match_info.get('observable'):
            match_str = f" | {match_info['changed_hits']}/{match_info['changed_total']}"
        elif match_info and not match_info.get('observable'):
            match_str = ' | Turn cube'
        label = f'AR {step_idx + 1}/{total_steps}: {notation} (View {visible_face}){match_str}'
        box_w = max(165, len(label) * 9 + 14)
        tx = int(np.clip(tag_pt[0] - box_w / 2.0, 8, vis.shape[1] - box_w - 8))
        ty = int(np.clip(tag_pt[1], 28, vis.shape[0] - 12))
        cv2.rectangle(vis, (tx - 6, ty - 22), (tx + box_w, ty + 6), (15, 23, 42), -1)
        cv2.rectangle(vis, (tx - 6, ty - 22), (tx + box_w, ty + 6), (255, 225, 60), 1)
        cv2.putText(vis, label, (tx, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 240, 120), 2, cv2.LINE_AA)

    if step_completed_flash:
        fh, fw = vis.shape[:2]
        flash_col = (50, 110, 255) if flash_kind == 'wrong' else (70, 240, 120)
        cv2.rectangle(vis, (6, 6), (fw - 7, fh - 7), flash_col, 9)

    return vis


class ARGuideTracker:
    """
    Multi-face closed-loop AR tracker:
      - Works on ANY of the 6 visible faces V in {U, R, F, D, L, B}
      - Specifically verifies the stickers on V that MUST change under the current move
      - Reports live match ratio so the user gets immediate real-time feedback
    """

    def __init__(self):
        self.active = False
        self.base_state = None
        self.moves = []
        self.states_timeline = []
        self.step_index = 0
        self._match_frames = 0
        self._match_target = 4  # ~0.15s snappy detection
        self.step_event_seq = 0
        self.flash_until = 0.0
        self.last_visible_face = 'F'
        self.last_match_info = None

    def start(self, base_state, moves, step_index=0):
        self.base_state = base_state
        self.moves = list(moves)
        self.states_timeline = [base_state]
        cur = base_state
        for m in self.moves:
            cur = apply_moves(cur, [m])
            self.states_timeline.append(cur)
        self.step_index = max(0, min(len(self.moves), int(step_index)))
        self.active = True
        self._match_frames = 0
        self.last_match_info = None

    def sync_step(self, step_index):
        if not self.moves:
            return
        self.step_index = max(0, min(len(self.moves), int(step_index)))
        self._match_frames = 0
        self.last_match_info = None

    def stop(self):
        self.active = False
        self._match_frames = 0
        self.last_match_info = None

    @property
    def current_notation(self):
        if not self.active or self.step_index >= len(self.moves):
            return None
        return self.moves[self.step_index]

    def check_completion(self, preview_colors):
        """
        Closed-loop visual step verification on ANY visible face V in {U, R, F, D, L, B}.
        Advances automatically once the changed stickers on V match the post-move state!
        """
        if not self.active or self.step_index >= len(self.moves):
            self.last_match_info = None
            return False

        visible_face = COLOR_TO_FACE.get(preview_colors[4])
        if not visible_face:
            self._match_frames = 0
            return False
        self.last_visible_face = visible_face

        offset = FACE_SLICE_OFFSET[visible_face]
        pre_v = self.states_timeline[self.step_index][offset:offset + 9]
        post_v = self.states_timeline[self.step_index + 1][offset:offset + 9]

        # Recommended face to show camera for the current move
        cur_mv = self.current_notation
        rec_face_zh = '红面（白面朝上）' if cur_mv and cur_mv[0] == 'B' else '绿面（白面朝上）'

        # Which stickers on the currently visible face V actually change under this move?
        changed_idx = [i for i in range(9) if pre_v[i] != post_v[i]]
        if not changed_idx:
            self._match_frames = 0
            self.last_match_info = {
                'visible_face': visible_face,
                'observable': False,
                'changed_hits': 0,
                'changed_total': 0,
                'total_hits': 0,
                'hint': f'⚠️ 当前对准【{COLOR_NAME_ZH[visible_face]}面】，看不到 {cur_mv} 变化！请转到【{rec_face_zh}】朝向镜头',
            }
            return False

        obs_v = ''.join(COLOR_TO_FACE.get(c, '?') for c in preview_colors)
        changed_hits = sum(1 for i in changed_idx if obs_v[i] == post_v[i])
        pre_changed_hits = sum(1 for i in changed_idx if obs_v[i] == pre_v[i])
        total_hits = sum(1 for a, b in zip(obs_v, post_v) if a == b)

        needed_changed = max(1, math.ceil(len(changed_idx) * 0.67))
        matched = (
            changed_hits >= needed_changed
            and total_hits >= 7
            and changed_hits > pre_changed_hits
        )

        self.last_match_info = {
            'visible_face': visible_face,
            'observable': True,
            'changed_hits': changed_hits,
            'changed_total': len(changed_idx),
            'total_hits': total_hits,
            'progress': round(min(1.0, (self._match_frames + (1 if matched else 0)) / float(self._match_target)), 2),
            'hint': f'✅ 盯着【{COLOR_NAME_ZH[visible_face]}面】执行 {cur_mv}（{MOVE_MANUAL_ZH.get(cur_mv, "")}）· 匹配 {changed_hits}/{len(changed_idx)}',
        }

        if matched:
            self._match_frames += 1
        else:
            self._match_frames = 0

        if self._match_frames >= self._match_target:
            self._match_frames = 0
            self.step_index += 1
            self.step_event_seq += 1
            self.flash_until = time.time() + 0.5
            return True
        return False
