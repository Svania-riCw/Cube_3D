#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6DoF Camera Pose Estimation (solvePnP IPPE_SQUARE) + 3D AR Move Arrow Renderer
+ Closed-Loop Visual Step Completion Verification.

Physical cube coordinate system (millimeters, standard 56mm speedcube):
  - Front face (F) lies on plane z = 0:
      TL = (-28, -28, 0), TR = (+28, -28, 0), BR = (+28, +28, 0), BL = (-28, +28, 0)
  - Cube body extends into +Z: z in [0, +56] (center at (0, 0, +28))
  - +X = Right (R), +Y = Down (D), -Y = Up (U), -Z = toward camera (F)
"""

import json
import math
import os
import time
import cv2
import numpy as np

from cube_model import COLOR_TO_FACE, apply_moves

CUBE_HALF_MM = 28.0  # 56mm standard 3x3x3 speedcube
CUBE_SIZE_MM = 56.0
CALIB_FILE = os.path.expanduser('~/.config/qbr/camera_calib.json')

# 3D object points for front face corners [TL, TR, BR, BL]
FRONT_FACE_3D = np.array([
    [-CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
    [ CUBE_HALF_MM, -CUBE_HALF_MM, 0.0],
    [ CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
    [-CUBE_HALF_MM,  CUBE_HALF_MM, 0.0],
], dtype=np.float32)

# Full 3D cube 8 vertices for subtle AR wireframe projection
CUBE_VERTS_3D = np.array([
    [-28, -28,  0], [ 28, -28,  0], [ 28,  28,  0], [-28,  28,  0],
    [-28, -28, 56], [ 28, -28, 56], [ 28,  28, 56], [-28,  28, 56],
], dtype=np.float32)

CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # front
    (4, 5), (5, 6), (6, 7), (7, 4),  # back
    (0, 4), (1, 5), (2, 6), (3, 7),  # depth
]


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
    f = float(frame_w) * 0.96  # ~614 px for 640x480 standard webcam (~55 deg HFOV)
    K = np.array([
        [f, 0.0, frame_w / 2.0],
        [0.0, f, frame_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    return K, dist, False


def estimate_cube_pose(quad_2d, K, dist):
    """
    Estimate 6DoF cube pose (rvec, tvec) from the 4 ordered front-face corners
    using IPPE (Infinitesimal Plane-Based Pose Estimation) + Levenberg-Marquardt
    refinement, selecting the physically valid solution (tz > 0, front facing camera).

    Returns dict with ok, rvec, tvec, euler_deg (pitch, yaw, roll), distance_cm,
    and reprojection_error_px.
    """
    pts2d = np.asarray(quad_2d, dtype=np.float64).reshape(4, 2)
    obj3d = FRONT_FACE_3D.astype(np.float64)

    candidates = []
    try:
        n_sol, rvecs, tvecs, _errs = cv2.solvePnPGeneric(
            obj3d, pts2d, K, dist, flags=cv2.SOLVEPNP_IPPE
        )
        for rv, tv in zip(rvecs, tvecs):
            if float(tv[2, 0]) <= 10.0:
                continue
            # Ensure front face normal (0, 0, -1) points toward camera (dot(R @ [0,0,-1], -t) > 0)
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

    # Nonlinear Levenberg-Marquardt refinement for sub-pixel reprojection accuracy
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj3d, pts2d, K, dist, rvec, tvec)
    except Exception:
        pass

    proj, _ = cv2.projectPoints(obj3d, rvec, tvec, K, dist)
    proj = proj.reshape(4, 2)
    reproj_err = float(np.mean(np.linalg.norm(proj - pts2d, axis=1)))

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


def _generate_move_arrow_paths_3d(notation):
    """
    Generate 3D polyline arrow paths (in cube mm coords) for any Singmaster move
    when the user holds Green (F) facing the camera and White (U) on top.
    Returns list of (pts3d, color_bgr) tuples.
    """
    face = notation[0]
    suffix = notation[1:]
    is_double = suffix == '2'
    is_prime = suffix == "'"
    z_front = -5.5  # float slightly in front of front stickers for crisp visibility
    n_pts = 18

    # Primary arrow color: bright cyan for 90 deg, vivid gold for 180 deg
    col = (35, 225, 255) if is_double else (255, 235, 45)
    paths = []

    if face in ('U', 'D'):
        y = -18.7 if face == 'U' else 18.7
        # U CW -> moves top row LEFT (+x -> -x); D CW -> moves bottom row RIGHT (-x -> +x)
        go_left = (face == 'U') ^ is_prime
        x0, x1 = (23.0, -23.0) if go_left else (-23.0, 23.0)
        xs = np.linspace(x0, x1, n_pts)
        # Subtle outward bow in Z for 3D depth feel
        zs = z_front - 4.0 * np.sin(np.linspace(0, math.pi, n_pts))
        pts = np.stack([xs, np.full(n_pts, y), zs], axis=1)
        paths.append((pts, col))
        if is_double:
            # Second parallel arrow to visually emphasize 180-degree double turn
            y2 = y + (5.5 if face == 'U' else -5.5)
            pts2 = np.stack([xs, np.full(n_pts, y2), zs], axis=1)
            paths.append((pts2, (50, 175, 255)))

    elif face in ('R', 'L'):
        x = 18.7 if face == 'R' else -18.7
        # R CW -> moves right col UP (+y -> -y); L CW -> moves left col DOWN (-y -> +y)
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
        # Curved circular arc on front plane z = -6
        # In image coords (+X right, +Y down), increasing angle goes CLOCKWISE!
        r = 19.5
        if is_double:
            a0, a1 = -150.0, 60.0
        elif not is_prime:
            a0, a1 = -135.0, 15.0  # CW
        else:
            a0, a1 = 15.0, -135.0  # CCW
        angles = np.radians(np.linspace(a0, a1, n_pts))
        pts = np.stack([r * np.cos(angles), r * np.sin(angles), np.full(n_pts, z_front - 1.5)], axis=1)
        paths.append((pts, col))

    elif face == 'B':
        # Curved halo arc around the back plane (z = +48, larger radius = 34mm so visible around cube)
        # B CW viewed from back = CCW viewed from front!
        r = 35.0
        if is_double:
            a0, a1 = 20.0, -170.0
        elif not is_prime:
            a0, a1 = -25.0, -155.0  # CCW from front == CW from back
        else:
            a0, a1 = -155.0, -25.0  # CW from front == CCW from back
        angles = np.radians(np.linspace(a0, a1, n_pts))
        pts = np.stack([r * np.cos(angles), r * np.sin(angles), np.full(n_pts, 46.0)], axis=1)
        paths.append((pts, (255, 130, 220)))

    return paths


def draw_ar_overlay(vis, pose, notation, step_idx, total_steps, K, dist, step_completed_flash=False):
    """
    Draw 3D AR cube wireframe, 3D XYZ coordinate axes, and animated 3D move arrow
    projected onto the real Rubik's Cube via cv2.projectPoints.
    """
    if not pose or not pose.get('ok'):
        return vis

    rvec, tvec = pose['rvec'], pose['tvec']

    # 1. Subtle 3D cube wireframe (depth edges into +Z)
    verts_2d = _project_3d(CUBE_VERTS_3D, rvec, tvec, K, dist).astype(np.int32)
    for i, j in CUBE_EDGES[4:]:  # back + depth edges (front quad already drawn)
        cv2.line(vis, tuple(verts_2d[i]), tuple(verts_2d[j]), (180, 210, 255), 1, cv2.LINE_AA)

    # 2. Compact 3D RGB coordinate triad at top-left corner (shows true 6DoF orientation!)
    axis_len = 16.0
    axes_3d = np.array([
        [-28.0, -28.0, 0.0],
        [-28.0 + axis_len, -28.0, 0.0],  # +X (Red)
        [-28.0, -28.0 + axis_len, 0.0],  # +Y (Green)
        [-28.0, -28.0, -axis_len],       # -Z out toward camera (Blue)
    ], dtype=np.float32)
    ax_2d = _project_3d(axes_3d, rvec, tvec, K, dist).astype(np.int32)
    origin = tuple(ax_2d[0])
    cv2.line(vis, origin, tuple(ax_2d[1]), (45, 55, 245), 2, cv2.LINE_AA)
    cv2.line(vis, origin, tuple(ax_2d[2]), (65, 235, 85), 2, cv2.LINE_AA)
    cv2.line(vis, origin, tuple(ax_2d[3]), (250, 145, 45), 2, cv2.LINE_AA)

    # 3. Animated 3D AR Move Arrow
    if notation:
        paths = _generate_move_arrow_paths_3d(notation)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 7.5)
        thickness = 5 if pulse > 0.4 else 4

        for pts3d, color in paths:
            pts2d = _project_3d(pts3d, rvec, tvec, K, dist)
            pts_int = pts2d.astype(np.int32).reshape((-1, 1, 2))
            # Dark shadow stroke for high contrast against white/yellow stickers
            cv2.polylines(vis, [pts_int], False, (10, 15, 30), thickness + 4, cv2.LINE_AA)
            cv2.polylines(vis, [pts_int], False, color, thickness, cv2.LINE_AA)

            # Marching animated bright bead along arrow shaft
            bead_i = int((time.time() * 14.0) % len(pts2d))
            bx, by = int(pts2d[bead_i, 0]), int(pts2d[bead_i, 1])
            cv2.circle(vis, (bx, by), 5, (255, 255, 255), -1, cv2.LINE_AA)

            # Draw crisp triangular arrowhead at end of path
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
                tri = np.array([tip, left, right], dtype=np.int32)
                cv2.fillConvexPoly(vis, tri, (10, 15, 30), cv2.LINE_AA)
                tri_inner = np.array([p_end + u * 3.0, p_end - u * 11.0 + perp * 7.0, p_end - u * 11.0 - perp * 7.0], dtype=np.int32)
                cv2.fillConvexPoly(vis, tri_inner, color, cv2.LINE_AA)

        # Floating 3D notation tag above cube
        tag_pt = _project_3d([[0.0, -39.0, -4.0]], rvec, tvec, K, dist)[0]
        tx, ty = int(np.clip(tag_pt[0] - 46, 8, vis.shape[1] - 135)), int(np.clip(tag_pt[1], 28, vis.shape[0] - 12))
        label = f'AR {step_idx + 1}/{total_steps}: {notation}'
        cv2.rectangle(vis, (tx - 6, ty - 22), (tx + 128, ty + 6), (15, 23, 42), -1)
        cv2.rectangle(vis, (tx - 6, ty - 22), (tx + 128, ty + 6), (255, 225, 60), 1)
        cv2.putText(vis, label, (tx, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 240, 120), 2, cv2.LINE_AA)

    if step_completed_flash:
        fh, fw = vis.shape[:2]
        cv2.rectangle(vis, (6, 6), (fw - 7, fh - 7), (70, 240, 120), 8)

    return vis


class ARGuideTracker:
    """Tracks current solution step and performs closed-loop visual step verification."""

    def __init__(self):
        self.active = False
        self.base_state = None
        self.moves = []
        self.states_timeline = []  # length = len(moves) + 1
        self.step_index = 0
        self._match_frames = 0
        self._match_target = 6  # ~0.2s steady match on front face F
        self.step_event_seq = 0
        self.flash_until = 0.0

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

    def sync_step(self, step_index):
        if not self.moves:
            return
        self.step_index = max(0, min(len(self.moves), int(step_index)))
        self._match_frames = 0

    def stop(self):
        self.active = False
        self._match_frames = 0

    @property
    def current_notation(self):
        if not self.active or self.step_index >= len(self.moves):
            return None
        return self.moves[self.step_index]

    def check_completion(self, preview_colors):
        """
        Closed-loop check: if the user holds Green (F) facing the camera and the
        observed 9 stickers on F match the expected post-move F face (and differ
        from the pre-move F face), automatically advance to the next step!
        """
        if not self.active or self.step_index >= len(self.moves):
            return False

        # Must be looking at front face F (green center)
        if preview_colors[4] != 'green':
            self._match_frames = 0
            return False

        pre_f = self.states_timeline[self.step_index][18:27]
        post_f = self.states_timeline[self.step_index + 1][18:27]

        # Moves that only touch B do not change F; require manual step button
        if pre_f == post_f:
            self._match_frames = 0
            return False

        obs_f = ''.join(COLOR_TO_FACE.get(c, '?') for c in preview_colors)
        matches = sum(1 for a, b in zip(obs_f, post_f) if a == b)
        pre_matches = sum(1 for a, b in zip(obs_f, pre_f) if a == b)

        # Require >= 8/9 match with target post-move state AND strictly closer to post than pre
        if matches >= 8 and matches > pre_matches:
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
