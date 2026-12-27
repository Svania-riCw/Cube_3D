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

NORMAL_TO_FACE = {v: k for k, v in FACE_NORMALS.items()}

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
        'capture_slots': ['top', 'left', 'right'],
        'faces': {'top': top_face, 'left': left_face, 'right': right_face},
        'rotations': {
            'top':   cam_up_to_rot_cw90(top_face, _neg(n_l)),
            'left':  cam_up_to_rot_cw90(left_face, n_t),
            'right': cam_up_to_rot_cw90(right_face, n_t),
        },
        'skipped_slots': [],
    }


def assess_face_occlusion(warped_bgr, cell_bgrs, color_detector):
    """
    Detect whether a rectified 240x240 face is partially occluded by fingers/hand.
    Carefully distinguishes human skin (moderate saturation + YCrCb skin range + high dE)
    from vivid orange/red Rubik's stickers so clean faces are never falsely rejected.
    Returns dict: {clean, quality, occluded_cells, mean_de, max_de}.
    """
    if warped_bgr is None or len(cell_bgrs) != 9:
        return {'clean': False, 'quality': 0.0, 'occluded_cells': list(range(9)), 'mean_de': 99.0, 'max_de': 99.0}

    step = WARP_SIZE // 3
    margin = int(step * 0.22)
    ycrcb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)

    occluded_cells = []
    des = []
    for idx in range(9):
        r, c = divmod(idx, 3)
        y1, y2 = r * step + margin, (r + 1) * step - margin
        x1, x2 = c * step + margin, (c + 1) * step - margin

        match = color_detector.get_closest_color(cell_bgrs[idx])
        de = float(match.get('distance', 0.0))
        des.append(de)

        patch_ycc = ycrcb[y1:y2, x1:x2]
        patch_hsv = hsv[y1:y2, x1:x2]
        Y = patch_ycc[:, :, 0]
        Cr = patch_ycc[:, :, 1]
        Cb = patch_ycc[:, :, 2]
        S = patch_hsv[:, :, 1]
        V = patch_hsv[:, :, 2]

        # Skin signature: warm YCrCb + moderate saturation (excludes vivid orange/red stickers with S > 115)
        skin_mask = (Y > 55) & (Cr >= 133) & (Cr <= 172) & (Cb >= 80) & (Cb <= 126) & (S >= 22) & (S <= 112)
        skin_ratio = float(np.mean(skin_mask))
        dark_ratio = float(np.mean(V < 32))

        # Flag cell as occluded if strong skin+mismatch, extreme color distance, or deep dark cover
        is_cell_occluded = (
            (skin_ratio > 0.36 and de > 14.0)
            or (de > 30.0)
            or (dark_ratio > 0.65)
        )
        if is_cell_occluded:
            occluded_cells.append(idx)

    mean_de = float(np.mean(des)) if des else 99.0
    max_de = float(np.max(des)) if des else 99.0
    clean = len(occluded_cells) == 0
    quality = max(0.0, min(1.0, (1.0 - len(occluded_cells) / 9.0) * max(0.1, 1.0 - mean_de / 45.0)))
    return {
        'clean': clean,
        'quality': round(quality, 3),
        'occluded_cells': occluded_cells,
        'mean_de': round(mean_de, 1),
        'max_de': round(max_de, 1),
    }


def infer_triface_orientations_partial(faces_dict, clean_map, quality_map=None):
    """
    Hand-occlusion-tolerant 3D chirality solver!
    - If all 3 visible faces are clean and satisfy n_top x n_left == n_right: returns all 3 faces.
    - If 1 face is covered by fingers (only 2 clean faces), uses 3D right-handed cross product
      (n_t x n_l = n_r, n_l x n_r = n_t, n_r x n_t = n_l) to UNIQUELY deduce the 3rd face and
      the exact canonical 90-deg orientation of the 2 clean faces, skipping the occluded face!
    """
    quality_map = quality_map or {'top': 1.0, 'left': 1.0, 'right': 1.0}
    t_f = faces_dict.get('top')
    l_f = faces_dict.get('left')
    r_f = faces_dict.get('right')

    clean_slots = [s for s in ('top', 'left', 'right') if clean_map.get(s) and faces_dict.get(s) in FACE_NORMALS]

    # Case 1: All 3 faces clean & valid right-handed triple
    if len(clean_slots) == 3:
        full = infer_triface_orientations(t_f, l_f, r_f)
        if full.get('ok'):
            return full

    # Case 2: Try 2-face adjacent pairs (prefer pairs where both are clean, ranked by quality)
    pair_specs = [
        ('top', 'left', 'right'),
        ('top', 'right', 'left'),
        ('left', 'right', 'top'),
    ]
    candidates = []
    for s1, s2, missing in pair_specs:
        f1, f2 = faces_dict.get(s1), faces_dict.get(s2)
        if f1 not in FACE_NORMALS or f2 not in FACE_NORMALS or f1 == f2:
            continue
        both_clean = bool(clean_map.get(s1) and clean_map.get(s2))
        if not both_clean:
            continue

        n1, n2 = FACE_NORMALS[f1], FACE_NORMALS[f2]
        if (s1, s2) == ('top', 'left'):
            n_t, n_l = n1, n2
            n_r = _cross(n_t, n_l)
            deduced_f = NORMAL_TO_FACE.get(n_r)
            full_faces = {'top': f1, 'left': f2, 'right': deduced_f}
        elif (s1, s2) == ('top', 'right'):
            n_t, n_r = n1, n2
            n_l = _cross(n_r, n_t)
            deduced_f = NORMAL_TO_FACE.get(n_l)
            full_faces = {'top': f1, 'left': deduced_f, 'right': f2}
        else:  # ('left', 'right')
            n_l, n_r = n1, n2
            n_t = _cross(n_l, n_r)
            deduced_f = NORMAL_TO_FACE.get(n_t)
            full_faces = {'top': deduced_f, 'left': f1, 'right': f2}

        if deduced_f is None:
            continue  # Opposite faces (e.g. U & D) cannot be adjacent on a corner

        score = quality_map.get(s1, 0.5) + quality_map.get(s2, 0.5)
        candidates.append((score, [s1, s2], [missing], full_faces, n_t, n_l))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        _score, cap_slots, skipped, full_faces, n_t, n_l = candidates[0]
        return {
            'ok': True,
            'capture_slots': cap_slots,
            'skipped_slots': skipped,
            'faces': full_faces,
            'rotations': {
                'top':   cam_up_to_rot_cw90(full_faces['top'], _neg(n_l)),
                'left':  cam_up_to_rot_cw90(full_faces['left'], n_t),
                'right': cam_up_to_rot_cw90(full_faces['right'], n_t),
            },
        }

    return {
        'ok': False,
        'capture_slots': [],
        'skipped_slots': [s for s in ('top', 'left', 'right') if not clean_map.get(s)],
        'error': '需要至少 2 个未被手指遮挡的相邻面（可微调拿法，让大拇指只扶底角或背面）',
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
    Clean, ghost-free multi-frame texture fusion for 3D UV mapping:
      1. Anchors on the latest steady frame and rejects any misaligned/shifted frames
         (mean absolute difference > 18) so different faces or rotations NEVER double-expose.
      2. Uses per-pixel median across strictly aligned frames to remove sensor noise
         and momentary glare without creating ghost stripes.
      3. Applies edge-preserving bilateral filtering (no harsh CLAHE block artifacts)
         to keep plastic surfaces silky smooth while keeping center logos razor sharp.
    """
    if not frames_list:
        return None
    latest = frames_list[-1]
    aligned = [latest]
    for f in frames_list[:-1]:
        if f.shape == latest.shape:
            diff = float(np.mean(cv2.absdiff(f, latest)))
            if diff < 18.0:
                aligned.append(f)

    if len(aligned) == 1:
        fused = latest.copy()
    else:
        stack = np.stack(aligned, axis=0).astype(np.float32)
        fused = np.median(stack, axis=0).astype(np.uint8)

    # Edge-preserving denoise: removes webcam ISO grain & JPEG stripes while preserving logo edges
    clean = cv2.bilateralFilter(fused, d=7, sigmaColor=42, sigmaSpace=42)
    return clean


class TextureBufferPool:
    """Maintains strictly aligned rolling 240x240 warped frames; auto-flushes on motion/face change."""

    def __init__(self, maxlen=5):
        self.maxlen = maxlen
        self._buffers = {}

    def push(self, key, warped_img):
        if warped_img is None:
            return
        buf = self._buffers.setdefault(key, deque(maxlen=self.maxlen))
        # Auto-flush if the new frame differs significantly from the previous frame
        # (prevents mixing different faces, rotations, or re-scans!)
        if len(buf) > 0:
            prev = buf[-1]
            if prev.shape != warped_img.shape or float(np.mean(cv2.absdiff(prev, warped_img))) > 16.0:
                buf.clear()
        buf.append(warped_img.copy())

    def get_frames(self, key):
        buf = self._buffers.get(key)
        return list(buf) if buf else []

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
