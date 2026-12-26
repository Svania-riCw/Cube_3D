#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direction 1 + Direction 2 Core CV Engine:
  - 7-Keypoint 3-Face Simultaneous Homography Rectification (TOP / LEFT / RIGHT)
  - 3D Right-Handed Chirality Topology Verification & Exact Canonical Orientation
  - 7-Point Non-Coplanar 6DoF solvePnP (EPnP + Levenberg-Marquardt)
  - Multi-Frame De-Glare / De-Occlusion Texture Fusion (Temporal 40th-Percentile + Lab L-Flattening)
"""

from collections import deque
import math
import cv2
import numpy as np

from cube_topology import (
    FACE_NORMALS,
    _cross,
    _neg,
    cam_up_to_rot_cw90,
)

WARP_SIZE = 240
DST_QUAD = np.array(
    [[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]],
    dtype=np.float32,
)

# 7 non-coplanar 3D vertices of a 56mm speedcube ([-28, +28]^3 mm)
VERTS_7_3D_MM = np.array([
    [ 28.0,  28.0,  28.0],  # v0: center Y-junction
    [-28.0,  28.0, -28.0],  # v1: top-back apex
    [ 28.0,  28.0, -28.0],  # v2: top-right
    [ 28.0, -28.0, -28.0],  # v3: bottom-right
    [ 28.0, -28.0,  28.0],  # v4: bottom-front apex
    [-28.0, -28.0,  28.0],  # v5: bottom-left
    [-28.0,  28.0,  28.0],  # v6: top-left
], dtype=np.float64)

TRIFACE_INDICES = {
    'top':   [1, 2, 0, 6],  # TL, TR, BR, BL
    'left':  [6, 0, 4, 5],
    'right': [0, 2, 3, 4],
}

TRIFACE_WIRE_EDGES = [
    (0, 6), (0, 2), (0, 4),  # inner Y-junction
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),  # outer hexagon
]


def warp_three_faces(frame, kps7):
    """Simultaneously rectify TOP, LEFT-FRONT, and RIGHT-FRONT faces via 3 Homographies."""
    pts = np.asarray(kps7, dtype=np.float32).reshape(7, 2)
    warped_faces = {}
    quads = {}
    for slot_name, idxs in TRIFACE_INDICES.items():
        q = pts[idxs]
        area = float(cv2.contourArea(q.astype(np.int32)))
        if area < 900.0:
            return None, None
        H = cv2.getPerspectiveTransform(q, DST_QUAD)
        warped_faces[slot_name] = cv2.warpPerspective(frame, H, (WARP_SIZE, WARP_SIZE))
        quads[slot_name] = q
    return warped_faces, quads


def infer_triface_orientations(top_face, left_face, right_face):
    """
    Verify 3D right-handed cube chirality for an isometric 3-face corner (top, left, right)
    and return exact canonical 90-deg CW rotations for all 3 faces simultaneously.
    """
    if len({top_face, left_face, right_face}) != 3:
        return {'ok': False, 'error': '三个可见面的中心块颜色必须互不相同'}
    if any(f not in FACE_NORMALS for f in (top_face, left_face, right_face)):
        return {'ok': False, 'error': '存在未知的中心块面代号'}

    n_t = FACE_NORMALS[top_face]
    n_l = FACE_NORMALS[left_face]
    n_r = FACE_NORMALS[right_face]

    # Exact 3D right-handed cube chirality check: n_top x n_left MUST equal n_right!
    if _cross(n_t, n_l) != n_r:
        return {
            'ok': False,
            'error': f'三面中心色 ({top_face}, {left_face}, {right_face}) 不符合标准魔方三维手性关系，请微调角度或先做颜色校准',
        }

    return {
        'ok': True,
        'rotations': {
            'top':   cam_up_to_rot_cw90(top_face, _neg(n_l)),
            'left':  cam_up_to_rot_cw90(left_face, n_t),
            'right': cam_up_to_rot_cw90(right_face, n_t),
        },
    }


def rotate_texture_cw90(img, rot_cw90):
    """Rotate a square 240x240 face texture clockwise by rot_cw90 * 90 degrees."""
    k = rot_cw90 % 4
    if k == 0:
        return img.copy()
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def estimate_triface_pose_7pt(kps7, K, dist):
    """
    Non-coplanar 7-point 6DoF solvePnP (EPnP + Levenberg-Marquardt refinement).
    Zero planar flip ambiguity compared to 4-point coplanar PnP!
    """
    pts2d = np.asarray(kps7, dtype=np.float64).reshape(7, 2)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            VERTS_7_3D_MM, pts2d, K, dist, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or float(tvec[2, 0]) <= 10.0:
            return {'ok': False}
        rvec, tvec = cv2.solvePnPRefineLM(VERTS_7_3D_MM, pts2d, K, dist, rvec, tvec)
    except Exception:
        return {'ok': False}

    proj, _ = cv2.projectPoints(VERTS_7_3D_MM, rvec, tvec, K, dist)
    reproj_err = float(np.mean(np.linalg.norm(proj.reshape(7, 2) - pts2d, axis=1)))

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

    return {
        'ok': True,
        'rvec': rvec,
        'tvec': tvec,
        'R': R,
        'euler_deg': [round(pitch, 1), round(yaw, 1), round(roll, 1)],
        'distance_cm': round(float(np.linalg.norm(tvec)) / 10.0, 1),
        'reproj_err_px': round(reproj_err, 2),
        'num_points': 7,
    }


def fuse_clean_texture(frames_list):
    """
    Multi-frame de-glare & de-occlusion texture fusion:
      1. Computes per-pixel 40th percentile across aligned 240x240 frames (erasing
         moving specular glare spots and momentary finger occlusion).
      2. Applies gentle CLAHE on CIE Lab L-channel so lighting is uniform across
         all 6 faces when UV-mapped onto the 3D Rubik's Cube.
    """
    if not frames_list:
        return None
    if len(frames_list) == 1:
        fused = frames_list[0].copy()
    else:
        stack = np.stack(frames_list, axis=0).astype(np.float32)
        # 40th percentile suppresses bright white glare while preserving vivid sticker chroma
        q = 40 if len(frames_list) >= 3 else 50
        fused = np.percentile(stack, q, axis=0).astype(np.uint8)

    # Gentle illumination normalization on L channel only (preserves exact hues!)
    lab = cv2.cvtColor(fused, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    l_blend = cv2.addWeighted(l_ch, 0.55, l_eq, 0.45, 0)
    out = cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return out


class TextureBufferPool:
    """Maintains rolling aligned 240x240 warped frames for multi-frame fusion."""

    def __init__(self, maxlen=7):
        self.maxlen = maxlen
        self._buffers = {}

    def push(self, key, warped_img):
        buf = self._buffers.setdefault(key, deque(maxlen=self.maxlen))
        buf.append(warped_img.copy())

    def get_fused(self, key):
        buf = self._buffers.get(key)
        if not buf:
            return None
        return fuse_clean_texture(list(buf))

    def clear(self, key=None):
        if key is None:
            self._buffers.clear()
        elif key in self._buffers:
            self._buffers[key].clear()
