#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Headless OpenCV CV Pipeline for Cube 3D:
  - Scale- & tilt-tolerant 3x3 contour detection (+ 8-outer-sticker GAN logo center reconstruction)
  - Homography perspective rectification (240x240 fronto-parallel warp)
  - Glare-resistant sticker color extraction + raw BGR preservation for global 6x9 Lab optimization
  - Lucas-Kanade sparse optical flow tracking for free-rotation face transitions
  - Automatic stability-triggered face capture + 3D topology relative orientation alignment
"""

import json
import os
import threading
import time
import cv2
import numpy as np

try:
    import torch
    from ultralytics import YOLO
except Exception:
    torch = None
    YOLO = None

try:
    from neural_color_net import DEFAULT_ROI_WEIGHTS, NeuralColorClassifier
except Exception:
    DEFAULT_ROI_WEIGHTS = ''
    NeuralColorClassifier = None

from ar_guide import (
    ARGuideTracker,
    draw_ar_overlay,
    estimate_cube_pose,
    load_camera_intrinsics,
)
from closed_loop_coach import ClosedLoopARCoach
from colordetection import color_detector
from color_solver import solve_global_colors
from config import config
from constants import CUBE_PALETTE, STICKER_CONTOUR_COLOR
from cube_model import COLOR_TO_FACE
from cube_topology import (
    are_adjacent,
    classify_flow_direction,
    infer_transition_orientations,
    rotate_grid_3x3,
)
from geometry_refiner import (
    SE3PoseFilter,
    estimate_cube_pose_16pt,
    refine_cube_grid_16pt,
)
from move_tracker import LiveMoveTracker
from photometric_fusion import (
    compensate_multiview_gain,
    render_rpca_triplet,
    rpca_specular_separation,
)
from triface_engine import (
    TRIFACE_INDICES,
    TRIFACE_WIRE_EDGES,
    TextureBufferPool,
    assess_face_occlusion,
    estimate_triface_pose_7pt,
    infer_triface_orientations,
    infer_triface_orientations_partial,
    rotate_texture_cw90,
    warp_three_faces,
)

CALIBRATION_ORDER = ['green', 'red', 'blue', 'orange', 'white', 'yellow']
FACE_TO_COLOR_KEYS = ('U', 'R', 'F', 'D', 'L', 'B')

COLOR_BGR_DISPLAY = {
    'red':    (40, 40, 235),
    'orange': (25, 140, 255),
    'blue':   (235, 95, 30),
    'green':  (55, 200, 60),
    'white':  (245, 245, 245),
    'yellow': (20, 225, 250),
}

FLOW_DIR_ZH = {
    'LEFT':  '← 左滑（新面来自右侧）',
    'RIGHT': '→ 右滑（新面来自左侧）',
    'UP':    '↑ 上滑（新面来自底侧）',
    'DOWN':  '↓ 下滑（新面来自顶侧）',
    None:    '静止 / 等待旋转',
}

WARP_SIZE = 240
DST_QUAD = np.array(
    [[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]],
    dtype=np.float32,
)
DEFAULT_YOLO_WEIGHTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'models', 'cube_pose_best.pt')
)
DEFAULT_TRIFACE_WEIGHTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'models', 'cube_triface_best.pt')
)


class CameraScanner:
    """Thread-safe OpenCV webcam scanner with Homography, Optical Flow, and Auto-Scan."""

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._cam = None

        self.camera_ok = False
        self.camera_error = None
        self.detected = False
        self.reconstructed_center = False

        self._latest_jpeg = None
        self._latest_warped_jpeg = None
        self._latest_frame = None
        self._latest_warped = None
        self._latest_contours = []
        self._latest_quad = None

        self._average_sticker_colors = {}
        self.preview_colors = ['white'] * 9
        self.preview_raw_bgrs = [(240.0, 240.0, 240.0)] * 9
        self.preview_neural_logits = None  # [9, 6] ndarray when ConvNeXt RoI-Net is active
        self.preview_neural_embeds = None  # [9, 256] penultimate embeddings for Group-Theory TTA

        # Pretrained ConvNeXt-Tiny 3x3 RoIAlign Dual-Head color & validity classifier
        self._roi_net = None
        self.neural_color_available = False
        self.latest_neural_valid_prob = 0.0

        # Calibration state
        self.calibrate_mode = False
        self.calibrate_index = 0
        self.calibrated_colors = {}

        # Optical flow & free-rotation auto-scan state
        self.auto_scan_mode = True
        self.show_cv_overlay = True
        self._prev_gray = None
        self._prev_flow_pts = None
        self._last_cube_bbox = None  # (x1, y1, x2, y2)

        # YOLOv8-pose detectors: 4-kp single-face AND 7-kp 3-face isometric
        self._yolo = None
        self._yolo_triface = None
        self._yolo_device = 'cpu'
        self.yolo_available = False
        self.triface_available = False
        self.detector_mode = 'opencv'
        self.yolo_conf = 0.0
        self.detect_latency_ms = 0.0

        # Tri-face live state (TOP, LEFT, RIGHT simultaneously)
        self._latest_kps7 = None
        self._latest_triface_warped = {}
        self.triface_preview_colors = {'top': ['white'] * 9, 'left': ['white'] * 9, 'right': ['white'] * 9}
        self.triface_preview_bgrs = {}
        self.triface_chirality_ok = False
        self.triface_faces = {'top': None, 'left': None, 'right': None}
        self.triface_clean = {'top': False, 'left': False, 'right': False}
        self.triface_quality = {'top': 0.0, 'left': 0.0, 'right': 0.0}
        self._triface_topo = {'ok': False}
        self._triface_prev_kps7 = None
        self._triface_stable_sig = None
        self._triface_stable_frames = 0
        self._triface_last_auto_ts = 0.0
        self._face_capture_quality = {}  # 'U'..'B' -> quality score of stored face

        # Pillar 2: Multi-frame RPCA specular separation & canonical Albedo UV textures
        self._texture_pool = TextureBufferPool(maxlen=8)
        self._face_textures_bgr = {}  # 'U'..'B' -> RPCA diffuse 240x240 BGR ndarray (lossless for rotation)
        self.face_textures_jpeg = {}  # 'U'..'B' -> JPEG bytes of canonical Albedo face texture
        self._latest_rpca_jpeg = None
        self.latest_glare_removed = 0.0
        self.latest_gain_stats = None
        self.texture_version = 0

        self._init_yolo()

        # Pillar 1: 16-pt Sub-pixel 6DoF PnP + Lie-Group SE(3) Pose Filter
        self._cam_K, self._cam_dist, self.has_camera_calib = load_camera_intrinsics(640, 480)
        self._se3_filter = SE3PoseFilter()
        self._latest_pts16 = None
        self.latest_pose = None
        self.ar_guide = ARGuideTracker()
        self.coach = ClosedLoopARCoach()
        self.live_tracker = LiveMoveTracker()

        self._acc_flow_dx = 0.0
        self._acc_flow_dy = 0.0
        self._live_flow_vec = (0.0, 0.0)
        self._live_flow_segments = []  # list of ((x1,y1), (x2,y2))
        self.last_flow_dir = None

        self._prev_stable_quad = None
        self._stable_center_color = None
        self._stable_frames = 0
        self._steady_bgr_samples = []    # rolling raw BGRs over steady frames for temporal median
        self._steady_logit_samples = []  # rolling [9, 6] neural logits over steady frames for temporal mean
        self._steady_embed_samples = []  # rolling [9, 256] penultimate embeddings for Group-Theory TTA
        self._miss_frames = 0
        self._stable_target_frames = 5  # ~0.22s crisp lock with 5-frame temporal median (zero motion blur)
        self._capture_flash_until = 0.0
        self._last_single_auto_ts = {}  # face_char -> timestamp cooldown
        self._suspect_face = None       # set by Joint MAP solver if 1 face needs a cleaner re-flash

        # Tracking-by-Detection: brief anti-flicker hold only (never lingers on faces)
        self._tracked_quad = None
        self._track_lost_frames = 0
        self._max_track_hold_frames = 3  # ~0.1s anti-flicker only

        # Topology tracking across auto-scanned faces
        self._last_captured_face = None
        self._first_face_anchored = False
        self._captured_raw_bgr = {}        # face_char ('U'..'B') -> 9 raw BGR tuples (canonical orientation)
        self._captured_neural_logits = {}  # face_char ('U'..'B') -> [9, 6] mean neural logits (canonical)
        self._captured_neural_embeds = {}  # face_char ('U'..'B') -> [9, 256] mean embeddings (canonical)
        self._captured_colors = {}         # face_char -> 9 color names (canonical orientation)
        self._captured_unrotated = {}      # face_char -> (raw_bgrs, colors, logits, embeds) before anchor
        self._auto_event_seq = 0
        self._auto_events = []          # monotonic event log for frontend sync

        # Init idle warped placeholder
        self._latest_warped_jpeg = self._encode_idle_warped()

    def _init_yolo(self):
        if YOLO is None:
            return
        self._yolo_device = 0 if (torch is not None and torch.cuda.is_available()) else 'cpu'
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)

        if os.path.exists(DEFAULT_YOLO_WEIGHTS):
            try:
                self._yolo = YOLO(DEFAULT_YOLO_WEIGHTS)
                self._yolo.predict(dummy, imgsz=640, conf=0.45, device=self._yolo_device, verbose=False)
                self.yolo_available = True
                self.detector_mode = 'yolo'
            except Exception:
                self._yolo = None
                self.yolo_available = False

        if os.path.exists(DEFAULT_TRIFACE_WEIGHTS):
            try:
                self._yolo_triface = YOLO(DEFAULT_TRIFACE_WEIGHTS)
                self._yolo_triface.predict(dummy, imgsz=640, conf=0.45, device=self._yolo_device, verbose=False)
                self.triface_available = True
                # Keep single-face YOLO as rock-solid default for hands-free free-spin scanning;
                # users can switch to 3-face mode anytime via the mode button!
                if not self.yolo_available:
                    self.detector_mode = 'triface'
            except Exception:
                self._yolo_triface = None
                self.triface_available = False

        if NeuralColorClassifier is not None and DEFAULT_ROI_WEIGHTS and os.path.exists(DEFAULT_ROI_WEIGHTS):
            try:
                self._roi_net = NeuralColorClassifier(DEFAULT_ROI_WEIGHTS)
                self._roi_net.predict_one(np.zeros((WARP_SIZE, WARP_SIZE, 3), dtype=np.uint8))
                self.neural_color_available = True
            except Exception:
                self._roi_net = None
                self.neural_color_available = False

    def set_detector_mode(self, mode):
        with self._lock:
            if mode == 'triface' and self.triface_available:
                self.detector_mode = 'triface'
            elif mode == 'yolo' and self.yolo_available:
                self.detector_mode = 'yolo'
            else:
                self.detector_mode = 'opencv'
            self._average_sticker_colors.clear()
            self._stable_frames = 0
            self._tracked_quad = None
            self._latest_kps7 = None
            self._texture_pool.clear()
        return self.get_status()

    def _detect_with_triface_yolo(self, frame, conf_thresh=0.35):
        """Predict 7 ordered isometric cube vertices (v0..v6) and rectify all 3 visible faces."""
        if self._yolo_triface is None:
            return None, None, 0.0
        res = self._yolo_triface.predict(
            frame, imgsz=640, conf=conf_thresh, device=self._yolo_device, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return None, None, 0.0
        order = res.boxes.conf.argsort(descending=True).tolist()
        for idx in order:
            conf = float(res.boxes.conf[idx].item())
            kps7 = res.keypoints.xy[idx].cpu().numpy()[:7].astype(np.float32)
            warped_dict, _quads = warp_three_faces(frame, kps7)
            if warped_dict is None:
                continue
            valid_faces = sum(1 for w in warped_dict.values() if self._is_valid_cube_patch(w))
            if valid_faces >= 2:
                return warped_dict, kps7, conf
        return None, None, 0.0

    def _get_fused_or(self, pool_key, fallback):
        """Run Fast IALM-RPCA specular separation on rolling warped frames (fallback to latest frame)."""
        frames = self._texture_pool.get_frames(pool_key)
        if frames:
            rpca = rpca_specular_separation(frames)
            if rpca is not None:
                self.latest_glare_removed = rpca['glare_energy_removed']
                triplet = render_rpca_triplet(rpca)
                if triplet is not None:
                    ok_t, buf_t = cv2.imencode('.jpg', triplet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if ok_t:
                        self._latest_rpca_jpeg = buf_t.tobytes()
                return rpca['diffuse_bgr']
        return fallback

    def _store_canonical_face_texture(self, face_char, fused_warped, rot_cw90=0):
        """Rotate fused 240x240 clean photo texture to canonical URFDLB orientation and encode."""
        if fused_warped is None or face_char not in FACE_TO_COLOR_KEYS:
            return
        canon_tex = rotate_texture_cw90(fused_warped, rot_cw90)
        self._face_textures_bgr[face_char] = canon_tex
        ok, buf = cv2.imencode('.jpg', canon_tex, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            self.face_textures_jpeg[face_char] = buf.tobytes()
            self.texture_version += 1

    def rotate_captured_textures(self, rotations):
        """Apply additional CW 90-deg rotations (from 4^6 orientation CSP) to stored real face textures."""
        if not rotations:
            return
        changed = False
        with self._lock:
            for face_char, r_cw in rotations.items():
                r_mod = int(r_cw) % 4
                if r_mod == 0:
                    continue
                img = self._face_textures_bgr.get(face_char)
                if img is None:
                    continue
                rotated = rotate_texture_cw90(img, r_mod)
                self._face_textures_bgr[face_char] = rotated
                ok, buf = cv2.imencode('.jpg', rotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    self.face_textures_jpeg[face_char] = buf.tobytes()
                    changed = True
            if changed:
                self.texture_version += 1

    def _is_valid_cube_patch(self, warped):
        """
        Lighting-invariant Physics-Based 3x3 Rubik's-vs-Face/Background verifier (~0.8ms).
        Verifies 3 structural laws of a real 3x3 Rubik's face (without relying on a stale palette):
          1. Outer-8 sticker uniformity (excludes center cap for GAN/brand logos) & no >=2 black/dead cells.
          2. Orthogonal 4-seam 3x3 grid alignment: ALL FOUR internal seam lines (x=1/3, 2/3; y=1/3, 2/3)
             must have significantly stronger RGB color gradients than sticker interiors.
             Human faces, glasses, hair, posters, and walls fail this (~0.7-1.1 vs 4.0-20.0 for cubes).
          3. Skin & Hair+Face ratio rejection (computes skin share among non-dark pixels to catch
             half-black-hair + half-face false positives, while preserving all-orange cubes via grid ratio).
        """
        if warped is None or warped.shape[0] < 120:
            return False

        # Downsample 240x240 -> 120x120 (INTER_AREA suppresses webcam ISO noise + 4x faster)
        small = cv2.resize(warped, (120, 120), interpolation=cv2.INTER_AREA)
        smooth = cv2.GaussianBlur(small, (3, 3), 0)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
        ycc = cv2.cvtColor(smooth, cv2.COLOR_BGR2YCrCb)

        step = 40
        margin = 10  # inner 20x20 per cell
        stds = []
        dark_dead = 0
        for idx in range(9):
            r, c = divmod(idx, 3)
            y1, y2 = r * step + margin, (r + 1) * step - margin
            x1, x2 = c * step + margin, (c + 1) * step - margin
            if idx != 4:
                patch = smooth[y1:y2, x1:x2]
                stds.append(float(np.mean(np.std(patch.reshape(-1, 3), axis=0))))
            ph = hsv[y1:y2, x1:x2]
            if float(np.mean(ph[:, :, 2])) < 52.0 and float(np.mean(ph[:, :, 1])) < 85.0:
                dark_dead += 1

        med_std = float(np.median(stds)) if stds else 99.0
        if med_std > 25.0 or dark_dead >= 2:
            return False

        # Orthogonal 4-seam 3x3 color-gradient alignment check (works on black-bordered & stickerless)
        sf = smooth.astype(np.float32)
        gx_c = np.max(np.abs(cv2.Sobel(sf, cv2.CV_32F, 1, 0, ksize=3)), axis=2)
        gy_c = np.max(np.abs(cv2.Sobel(sf, cv2.CV_32F, 0, 1, ksize=3)), axis=2)

        inner_idx = np.r_[12:28, 52:68, 92:108]
        no_center = np.ones((120, 120), dtype=bool)
        no_center[43:77, 43:77] = False

        v_inner = float(np.mean(gx_c[:, inner_idx][no_center[:, inner_idx]])) + 2.5
        h_inner = float(np.mean(gy_c[inner_idx, :][no_center[inner_idx, :]])) + 2.5

        r_v1 = float(np.percentile(gx_c[:, 34:47], 80)) / v_inner
        r_v2 = float(np.percentile(gx_c[:, 74:87], 80)) / v_inner
        r_h1 = float(np.percentile(gy_c[34:47, :], 80)) / h_inner
        r_h2 = float(np.percentile(gy_c[74:87, :], 80)) / h_inner

        min_r = min(r_v1, r_v2, r_h1, r_h2)
        mean_r = 0.25 * (r_v1 + r_v2 + r_h1 + r_h2)
        if min_r < 1.65 or mean_r < 2.4:
            return False

        # Skin & half-hair/half-face rejection (guarded by grid strength so crisp orange faces pass)
        skin = (
            (ycc[:, :, 0] > 50)
            & (ycc[:, :, 1] >= 133) & (ycc[:, :, 1] <= 173)
            & (ycc[:, :, 2] >= 77) & (ycc[:, :, 2] <= 127)
            & (hsv[:, :, 1] >= 18) & (hsv[:, :, 1] <= 112)
        )
        non_dark = hsv[:, :, 2] > 58
        skin_all = float(np.mean(skin))
        skin_nondark = float(np.sum(skin & non_dark) / max(1, int(np.sum(non_dark))))
        if min_r < 4.5 and (skin_all > 0.45 or (skin_all > 0.18 and skin_nondark > 0.45)):
            return False
        return True

    def _detect_with_yolo(self, frame, conf_thresh=0.46):
        """Predict 4 ordered front-face corners (TL, TR, BR, BL) via YOLOv8n-pose."""
        if self._yolo is None:
            return None, None, 0.0
        res = self._yolo.predict(
            frame, imgsz=640, conf=conf_thresh, device=self._yolo_device, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return None, None, 0.0

        # Check candidates in descending confidence order so a face never shadows a real cube!
        order = res.boxes.conf.argsort(descending=True).tolist()
        for idx in order:
            conf = float(res.boxes.conf[idx].item())
            kps = res.keypoints.xy[idx].cpu().numpy()[:4].astype(np.float32)
            area = float(cv2.contourArea(kps.astype(np.int32)))
            if area < 3200.0 or not cv2.isContourConvex(kps.astype(np.int32)):
                continue
            edges = [float(np.linalg.norm(kps[(i + 1) % 4] - kps[i])) for i in range(4)]
            if max(edges) < 1e-3 or min(edges) / max(edges) < 0.45:
                continue
            H = cv2.getPerspectiveTransform(kps, DST_QUAD)
            warped = cv2.warpPerspective(frame, H, (WARP_SIZE, WARP_SIZE))
            if self._is_valid_cube_patch(warped):
                return warped, kps, conf
        return None, None, 0.0

    def _encode_idle_warped(self):
        canvas = np.full((WARP_SIZE, WARP_SIZE, 3), (20, 27, 44), dtype=np.uint8)
        step = WARP_SIZE // 3
        for i in range(1, 3):
            cv2.line(canvas, (i * step, 0), (i * step, WARP_SIZE), (55, 68, 92), 1)
            cv2.line(canvas, (0, i * step), (WARP_SIZE, i * step), (55, 68, 92), 1)
        ok, buf = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else None

    def start(self):
        with self._lock:
            if self._running:
                return True
            self._running = True
            self.camera_error = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return True

    def stop(self):
        with self._lock:
            self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            if self._cam is not None:
                try:
                    self._cam.release()
                except Exception:
                    pass
                self._cam = None
            self.camera_ok = False
            self.detected = False
            self._latest_jpeg = None

    def _open_camera(self):
        cam = cv2.VideoCapture(self.camera_index)
        if not cam.isOpened():
            cam.release()
            return None
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_FPS, 30)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cam

    def _find_contours(self, dilated_frame):
        """
        Scale- & tilt-tolerant 3x3 sticker contour detection, including
        8-outer-sticker reconstruction for circular/logo center caps (e.g. GAN).
        """
        contours, _ = cv2.findContours(dilated_frame, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        final_contours = []

        # Step 1: Filter square/parallelogram-ish sticker contours across wide scale range
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.1 * perimeter, True)
            if len(approx) == 4:
                area = cv2.contourArea(contour)
                (x, y, w, h) = cv2.boundingRect(approx)
                ratio = w / float(h) if h else 0
                if 0.68 <= ratio <= 1.45 and 22 <= w <= 130 and 22 <= h <= 130 and area / (w * h) > 0.4:
                    final_contours.append((x, y, w, h))

        if len(final_contours) < 8:
            return [], False

        # Prefer larger foreground cube stickers over tiny background patterns
        final_contours.sort(key=lambda c: c[2] * c[3], reverse=True)

        # Step 2 & 3: Standard 9-neighbor detection around center sticker (with tilt/scale tolerance)
        found = False
        reconstructed = False
        matched_group = []

        for contour in final_contours:
            (x, y, w, h) = contour
            center_x = x + w / 2.0
            center_y = y + h / 2.0
            # Try typical sticker pitch factors (tight speedcubes ~1.35 to wider gaps ~1.55)
            for radius in (1.42, 1.55, 1.28):
                neighbor_positions = [
                    (center_x - w * radius, center_y - h * radius),
                    (center_x,              center_y - h * radius),
                    (center_x + w * radius, center_y - h * radius),
                    (center_x - w * radius, center_y),
                    (center_x,              center_y),
                    (center_x + w * radius, center_y),
                    (center_x - w * radius, center_y + h * radius),
                    (center_x,              center_y + h * radius),
                    (center_x + w * radius, center_y + h * radius),
                ]
                neighbors = []
                for (x3, y3) in neighbor_positions:
                    hit = None
                    for cand in final_contours:
                        (x2, y2, w2, h2) = cand
                        if not (0.68 <= w2 / float(w) <= 1.45 and 0.68 <= h2 / float(h) <= 1.45):
                            continue
                        if x2 < x3 < x2 + w2 and y2 < y3 < y2 + h2:
                            hit = cand
                            break
                    if hit is None or hit in neighbors:
                        break
                    neighbors.append(hit)
                if len(neighbors) == 9:
                    found = True
                    matched_group = neighbors
                    break
            if found:
                break

        # Step 3b: Tilt-aware 8-outer-sticker reconstruction (handles logo/circular center + tilt!)
        if not found:
            for i, (x1, y1, w1, h1) in enumerate(final_contours):
                cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
                for j, (x2, y2, w2, h2) in enumerate(final_contours):
                    if i == j:
                        continue
                    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
                    dy = cy2 - cy1
                    dx = cx2 - cx1
                    avg_w = (w1 + w2) / 2.0
                    avg_h = (h1 + h2) / 2.0
                    if not (2.0 * avg_h <= dy <= 4.0 * avg_h and abs(dx) <= 1.6 * avg_w):
                        continue
                    if not (0.7 <= w1 / float(w2) <= 1.4 and 0.7 <= h1 / float(h2) <= 1.4):
                        continue

                    center_x = (cx1 + cx2) / 2.0
                    center_y = (cy1 + cy2) / 2.0
                    down_x, down_y = dx / 2.0, dy / 2.0
                    right_x, right_y = down_y, -down_x

                    outer_offsets = [
                        (-1, -1), (0, -1), (1, -1),
                        (-1,  0),          (1,  0),
                        (-1,  1), (0,  1), (1,  1),
                    ]
                    matched = []
                    for col_off, row_off in outer_offsets:
                        tx = center_x + col_off * right_x + row_off * down_x
                        ty = center_y + col_off * right_y + row_off * down_y
                        hit = None
                        for cand in final_contours:
                            (cx, cy, cw, ch) = cand
                            if cx < tx < cx + cw and cy < ty < cy + ch:
                                hit = cand
                                break
                        if hit is None or hit in matched:
                            break
                        matched.append(hit)

                    if len(matched) == 8:
                        mw = int(round(sum(c[2] for c in matched) / 8.0))
                        mh = int(round(sum(c[3] for c in matched) / 8.0))
                        virtual_center = (
                            int(round(center_x - mw / 2.0)),
                            int(round(center_y - mh / 2.0)),
                            mw,
                            mh,
                        )
                        matched_group = matched + [virtual_center]
                        reconstructed = True
                        found = True
                        break
                if found:
                    break

        if not found:
            return [], False

        # Step 4: Sort top-left to bottom-right
        y_sorted = sorted(matched_group, key=lambda item: item[1])
        top_row = sorted(y_sorted[0:3], key=lambda item: item[0])
        middle_row = sorted(y_sorted[3:6], key=lambda item: item[0])
        bottom_row = sorted(y_sorted[6:9], key=lambda item: item[0])
        return top_row + middle_row + bottom_row, reconstructed

    def _compute_homography_warp(self, frame, contours):
        """
        Compute the 4-corner perspective quad from the 4 corner stickers (TL, TR, BR, BL)
        and warp the cube face to a 240x240 fronto-parallel rectified image via Homography.
        """
        tl = contours[0]  # (x, y, w, h)
        tr = contours[2]
        bl = contours[6]
        br = contours[8]

        src_quad = np.array([
            [tl[0],         tl[1]],
            [tr[0] + tr[2], tr[1]],
            [br[0] + br[2], br[1] + br[3]],
            [bl[0],         bl[1] + bl[3]],
        ], dtype=np.float32)

        H = cv2.getPerspectiveTransform(src_quad, DST_QUAD)
        warped = cv2.warpPerspective(frame, H, (WARP_SIZE, WARP_SIZE))
        return warped, src_quad

    def _extract_warped_cell_bgr(self, warped, idx, reconstructed_center):
        """Extract glare-resistant BGR from cell `idx` (0..8) of the 240x240 rectified face."""
        cell = WARP_SIZE // 3  # 80px
        r, c = divmod(idx, 3)
        y1, y2 = r * cell, (r + 1) * cell
        x1, x2 = c * cell, (c + 1) * cell
        patch = warped[y1:y2, x1:x2]

        if idx == 4:
            yy, xx = np.ogrid[:cell, :cell]
            rad = cell / 2.0
            dist = np.sqrt((xx - rad) ** 2 + (yy - rad) ** 2)
            circle_pixels = np.float32(patch[dist <= 0.82 * rad])
            if len(circle_pixels) >= 16:
                luma = circle_pixels.mean(axis=1)
                spread = float(np.percentile(luma, 90) - np.percentile(luma, 20))
                p85 = float(np.percentile(luma, 85))
                # Trigger logo-aware sampling when center was reconstructed OR shows high-contrast printed logo on bright cap
                if reconstructed_center or (spread > 42.0 and p85 > 160.0):
                    bright = circle_pixels[luma >= np.percentile(luma, 60)]
                    if len(bright) > 0:
                        return tuple(float(v) for v in bright.mean(axis=0))

        # Inner 44x44 region away from inter-sticker black gaps
        margin = 18
        roi = patch[margin:cell - margin, margin:cell - margin]
        pixels = np.float32(roi.reshape(-1, 3))
        if len(pixels) >= 16:
            # Trim top 15% specular glare & bottom 10% shadow/noise
            luma = pixels.mean(axis=1)
            lo = np.percentile(luma, 10)
            hi = np.percentile(luma, 85)
            mid = pixels[(luma >= lo) & (luma <= hi)]
            if len(mid) > 0:
                return tuple(float(v) for v in mid.mean(axis=0))
        return tuple(float(v) for v in pixels.mean(axis=0))

    def _update_optical_flow(self, gray, contours):
        """
        Track sparse Lucas-Kanade optical flow across the cube region to measure
        exact 2D motion direction during free-hand cube rotations.
        """
        fh, fw = gray.shape[:2]
        if len(contours) == 9:
            xs = [c[0] for c in contours] + [c[0] + c[2] for c in contours]
            ys = [c[1] for c in contours] + [c[1] + c[3] for c in contours]
            pad = 16
            self._last_cube_bbox = (
                max(0, min(xs) - pad),
                max(0, min(ys) - pad),
                min(fw, max(xs) + pad),
                min(fh, max(ys) + pad),
            )

        segments = []
        frame_dx, frame_dy = 0.0, 0.0

        if self._prev_gray is not None and self._prev_flow_pts is not None and len(self._prev_flow_pts) >= 4:
            nxt_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                self._prev_flow_pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
            )
            if nxt_pts is not None and status is not None:
                good_old = self._prev_flow_pts[status.ravel() == 1].reshape(-1, 2)
                good_new = nxt_pts[status.ravel() == 1].reshape(-1, 2)
                if len(good_old) >= 4:
                    diffs = good_new - good_old
                    # Use median displacement to reject outliers / background fingers
                    med_dx = float(np.median(diffs[:, 0]))
                    med_dy = float(np.median(diffs[:, 1]))
                    mag = float(np.hypot(med_dx, med_dy))
                    # Ignore tiny camera jitter (< 1.4 px) and huge tracking glitches (> 65 px)
                    if 1.4 <= mag <= 65.0:
                        frame_dx, frame_dy = med_dx, med_dy
                        # Only accumulate rotation flow AFTER at least 1 face has been captured
                        if self._last_captured_face is not None:
                            self._acc_flow_dx = self._acc_flow_dx * 0.94 + med_dx
                            self._acc_flow_dy = self._acc_flow_dy * 0.94 + med_dy
                            cand_dir = classify_flow_direction(self._acc_flow_dx, self._acc_flow_dy, min_mag=12.0)
                            if cand_dir is not None:
                                self.last_flow_dir = cand_dir

                    for p0, p1 in zip(good_old[::2], good_new[::2]):
                        if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 2.0:
                            segments.append(((int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1]))))

        # Reseed tracking grid inside cube bbox (or center region) every frame for crisp flow
        bbox = self._last_cube_bbox or (fw // 4, fh // 4, (3 * fw) // 4, (3 * fh) // 4)
        bx1, by1, bx2, by2 = bbox
        mask = np.zeros_like(gray)
        mask[by1:by2, bx1:bx2] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=36, qualityLevel=0.04, minDistance=12, mask=mask)
        if pts is None or len(pts) < 6:
            # Deterministic 5x5 grid fallback inside bbox
            gx = np.linspace(bx1 + 10, max(bx1 + 11, bx2 - 10), 5)
            gy = np.linspace(by1 + 10, max(by1 + 11, by2 - 10), 5)
            pts = np.array([[[x, y]] for y in gy for x in gx], dtype=np.float32)

        self._prev_gray = gray.copy()
        self._prev_flow_pts = pts
        self._live_flow_vec = (frame_dx, frame_dy)
        self._live_flow_segments = segments

    def _update_preview(self, warped, reconstructed_center, neural_pred=None):
        max_rounds = 3
        raw_bgrs = []
        cur_names = []

        for idx in range(9):
            avg_bgr = self._extract_warped_cell_bgr(warped, idx, reconstructed_center)
            raw_bgrs.append(avg_bgr)
            if neural_pred is None:
                cur_names.append(color_detector.get_closest_color(avg_bgr)['color_name'])

        if neural_pred is not None:
            cur_names = list(neural_pred['colors_9'])
            self.preview_neural_logits = neural_pred['logits_9x6'].copy()
            self.preview_neural_embeds = neural_pred['embeds_9x256'].copy()
            self.latest_neural_valid_prob = float(neural_pred['valid_prob'])
        else:
            self.preview_neural_logits = None
            self.preview_neural_embeds = None

        # Flush stale rolling color history the instant the visible face changes!
        if cur_names[4] != self.preview_colors[4]:
            self._average_sticker_colors.clear()

        updated_names = list(self.preview_colors)
        for idx in range(9):
            hist = self._average_sticker_colors.setdefault(idx, [])
            hist.append(cur_names[idx])
            if len(hist) > max_rounds:
                hist.pop(0)

            counts = {}
            for c in hist:
                counts[c] = counts.get(c, 0) + 1
            updated_names[idx] = max(counts, key=counts.get)

        self.preview_colors = updated_names
        self.preview_raw_bgrs = raw_bgrs

    def _quad_quality(self, quad):
        """Measure geometric cleanliness of detected 4-corner quad (reject oblique mid-turn frames)."""
        area = float(cv2.contourArea(quad.astype(np.int32)))
        if area < 4000.0:
            return 0.0, False
        edges = [
            float(np.linalg.norm(quad[(i + 1) % 4] - quad[i]))
            for i in range(4)
        ]
        min_e, max_e = min(edges), max(edges)
        if max_e < 1e-3:
            return 0.0, False
        squareness = min_e / max_e
        if squareness < 0.58:
            return 0.0, False
        conf_term = self.yolo_conf if self.detector_mode == 'yolo' else 0.85
        size_term = min(1.0, area / 20000.0)
        q = 0.50 * squareness + 0.35 * conf_term + 0.15 * size_term
        return round(float(q), 3), True

    def _process_auto_scan(self, quad):
        """
        Free-Spin Quality-Gated Auto-Collector:
        Let the user casually spin the cube in ANY order and ANY 90-deg hand rotation!
          - Rejects oblique mid-turn frames (squareness < 0.62 or small area).
          - Accumulates 6 steady frames (~0.20s) and computes per-sticker temporal MEDIAN BGR
            to eliminate motion blur, flicker, and momentary glare.
          - Automatically upgrades any suspect face flagged by the Joint MAP solver.
        """
        if not self.auto_scan_mode or self.calibrate_mode or self.ar_guide.active or self.coach.active or self.live_tracker.active:
            self._stable_frames = 0
            self._steady_bgr_samples.clear()
            self._steady_logit_samples.clear()
            self._steady_embed_samples.clear()
            self._miss_frames = 0
            return

        self._miss_frames = 0
        center_color = self.preview_colors[4]
        face_char = COLOR_TO_FACE.get(center_color)
        if not face_char:
            self._stable_frames = 0
            self._steady_bgr_samples.clear()
            self._steady_logit_samples.clear()
            self._steady_embed_samples.clear()
            return

        # Gate 1: Reject extreme mid-turn quads or low-confidence detections
        if self.detector_mode == 'yolo' and self.yolo_conf < 0.36:
            self._stable_frames = max(0, self._stable_frames - 1)
            return
        quad_q, geom_ok = self._quad_quality(quad)
        if not geom_ok:
            self._stable_frames = max(0, self._stable_frames - 1)
            return

        # Gate 2: Don't repeatedly re-trigger on the EXACT same face still held in front of camera;
        # turning to ANY other face (or pulling away >0.5s) immediately allows clean capture/update!
        now = time.time()
        is_suspect = (self._suspect_face == face_char)
        if face_char == self._last_captured_face and not is_suspect:
            self._stable_frames = 0
            self._steady_bgr_samples.clear()
            self._steady_logit_samples.clear()
            self._steady_embed_samples.clear()
            self._acc_flow_dx = 0.0
            self._acc_flow_dy = 0.0
            self.last_flow_dir = None
            self._prev_stable_quad = quad
            return
        if is_suspect and (now - self._last_single_auto_ts.get(face_char, 0.0)) < 1.0:
            self._stable_frames = 0
            self._steady_bgr_samples.clear()
            self._steady_logit_samples.clear()
            self._steady_embed_samples.clear()
            return

        # Gate 3: Measure crisp handheld stability & collect temporal BGR + neural logit/embed samples
        is_steady = False
        if self._prev_stable_quad is not None and self._stable_center_color == center_color:
            mean_shift = float(np.mean(np.linalg.norm(quad - self._prev_stable_quad, axis=1)))
            if mean_shift < 10.5:
                is_steady = True

        self._prev_stable_quad = quad
        self._stable_center_color = center_color

        if is_steady:
            self._stable_frames += 1
            self._steady_bgr_samples.append(list(self.preview_raw_bgrs))
            if self.preview_neural_logits is not None:
                self._steady_logit_samples.append(self.preview_neural_logits.copy())
            if self.preview_neural_embeds is not None:
                self._steady_embed_samples.append(self.preview_neural_embeds.copy())
        else:
            self._stable_frames = 1
            self._steady_bgr_samples = [list(self.preview_raw_bgrs)]
            self._steady_logit_samples = (
                [self.preview_neural_logits.copy()] if self.preview_neural_logits is not None else []
            )
            self._steady_embed_samples = (
                [self.preview_neural_embeds.copy()] if self.preview_neural_embeds is not None else []
            )

        if self._stable_frames < self._stable_target_frames:
            return

        # Stability threshold reached -> compute per-sticker temporal MEDIAN BGR + MEAN logits/embeds!
        arr_samples = np.array(self._steady_bgr_samples[-self._stable_target_frames:], dtype=np.float64)
        med_bgrs = np.median(arr_samples, axis=0)
        raw_bgrs = [(float(b), float(g), float(r)) for b, g, r in med_bgrs]

        mean_logits = None
        mean_embeds = None
        if self._steady_logit_samples:
            mean_logits = np.mean(
                np.stack(self._steady_logit_samples[-self._stable_target_frames:], axis=0), axis=0
            ).astype(np.float32)
            if self._steady_embed_samples:
                mean_embeds = np.mean(
                    np.stack(self._steady_embed_samples[-self._stable_target_frames:], axis=0), axis=0
                ).astype(np.float32)
            face_to_cname = {'U': 'white', 'R': 'red', 'F': 'green', 'D': 'yellow', 'L': 'orange', 'B': 'blue'}
            stickers = [face_to_cname[FACE_TO_COLOR_KEYS[int(c)]] for c in np.argmax(mean_logits, axis=-1)]
            center_color = stickers[4]
            face_char = COLOR_TO_FACE.get(center_color, face_char)
        else:
            stickers = [color_detector.get_closest_color(bgr)['color_name'] for bgr in raw_bgrs]
            stickers[4] = center_color

        self._stable_frames = 0
        self._steady_bgr_samples.clear()
        self._steady_logit_samples.clear()
        self._steady_embed_samples.clear()
        self._last_single_auto_ts[face_char] = now
        self._capture_flash_until = now + 0.45
        rot_cw90 = 0
        note = ''
        retro_face = None
        retro_stickers = None
        flow_used = classify_flow_direction(self._acc_flow_dx, self._acc_flow_dy, min_mag=12.0) or self.last_flow_dir

        def _rot_arr(arr, rk):
            if arr is None:
                return None
            return np.asarray(rotate_grid_3x3(list(arr), rk), dtype=np.float32)

        if self._last_captured_face is None:
            self._captured_unrotated[face_char] = (raw_bgrs, stickers, mean_logits, mean_embeds)
            self._captured_raw_bgr[face_char] = raw_bgrs
            if mean_logits is not None:
                self._captured_neural_logits[face_char] = mean_logits
            if mean_embeds is not None:
                self._captured_neural_embeds[face_char] = mean_embeds
            self._captured_colors[face_char] = stickers
            self._face_capture_quality[face_char] = quad_q
            fused_tex = self._get_fused_or(f'single_{face_char}', self._latest_warped)
            self._store_canonical_face_texture(face_char, fused_tex, rot_cw90=0)
            self._texture_pool.clear(f'single_{face_char}')
            self._last_captured_face = face_char
            self._first_face_anchored = False
            note = f'已自动录入第 1/6 面 ({face_char})，随便转动展示其余面即可'
        else:
            prev_face = self._last_captured_face
            if are_adjacent(prev_face, face_char) and flow_used is not None and not is_suspect:
                topo = infer_transition_orientations(prev_face, face_char, flow_used)
                if topo['ok']:
                    rot_cw90 = topo['new_rot_cw90']
                    oriented_bgrs = rotate_grid_3x3(raw_bgrs, rot_cw90)
                    oriented_stickers = rotate_grid_3x3(stickers, rot_cw90)
                    self._captured_raw_bgr[face_char] = oriented_bgrs
                    if mean_logits is not None:
                        self._captured_neural_logits[face_char] = _rot_arr(mean_logits, rot_cw90)
                    if mean_embeds is not None:
                        self._captured_neural_embeds[face_char] = _rot_arr(mean_embeds, rot_cw90)
                    self._captured_colors[face_char] = oriented_stickers
                    self._face_capture_quality[face_char] = quad_q
                    fused_tex = self._get_fused_or(f'single_{face_char}', self._latest_warped)
                    self._store_canonical_face_texture(face_char, fused_tex, rot_cw90=rot_cw90)
                    self._texture_pool.clear(f'single_{face_char}')

                    if not self._first_face_anchored and prev_face in self._captured_unrotated:
                        prev_raw, prev_stk, prev_lg, prev_emb = self._captured_unrotated[prev_face]
                        prev_rot = topo['prev_rot_cw90']
                        self._captured_raw_bgr[prev_face] = rotate_grid_3x3(prev_raw, prev_rot)
                        if prev_lg is not None:
                            self._captured_neural_logits[prev_face] = _rot_arr(prev_lg, prev_rot)
                        if prev_emb is not None:
                            self._captured_neural_embeds[prev_face] = _rot_arr(prev_emb, prev_rot)
                        self._captured_colors[prev_face] = rotate_grid_3x3(prev_stk, prev_rot)
                        prev_tex = self._face_textures_bgr.get(prev_face)
                        if prev_tex is not None and prev_rot != 0:
                            self._store_canonical_face_texture(prev_face, prev_tex, rot_cw90=prev_rot)
                        self._first_face_anchored = True
                        if prev_rot != 0:
                            retro_face = prev_face
                            retro_stickers = list(self._captured_colors[prev_face])
                    else:
                        self._first_face_anchored = True

                    self._last_captured_face = face_char
                    n_done = len(self._captured_raw_bgr)
                    note = f'已自动录入 {face_char} 面（{n_done}/6），扫齐后自动全局推理朝向与纠错'
                    stickers = oriented_stickers
            else:
                self._captured_raw_bgr[face_char] = raw_bgrs
                if mean_logits is not None:
                    self._captured_neural_logits[face_char] = mean_logits
                if mean_embeds is not None:
                    self._captured_neural_embeds[face_char] = mean_embeds
                self._captured_colors[face_char] = stickers
                self._face_capture_quality[face_char] = quad_q
                fused_tex = self._get_fused_or(f'single_{face_char}', self._latest_warped)
                self._store_canonical_face_texture(face_char, fused_tex, rot_cw90=0)
                self._texture_pool.clear(f'single_{face_char}')
                self._last_captured_face = face_char
                n_done = len(self._captured_raw_bgr)
                if is_suspect:
                    self._suspect_face = None
                    note = f'✅ 已刷新【{face_char}】面采样，正在自动重新推理 54 格状态...'
                else:
                    note = f'已自动录入 {face_char} 面（{n_done}/6），任意方向继续转动即可'

        self._acc_flow_dx = 0.0
        self._acc_flow_dy = 0.0
        self.last_flow_dir = None

        self._auto_event_seq += 1
        self._auto_events.append({
            'seq': self._auto_event_seq,
            'face': face_char,
            'stickers': list(stickers),
            'rot_cw90': rot_cw90,
            'flow_dir': flow_used,
            'note': note,
            'retro_face': retro_face,
            'retro_stickers': retro_stickers,
            'raw_faces_count': len(self._captured_raw_bgr),
        })
        if len(self._auto_events) > 20:
            self._auto_events.pop(0)

    def _process_triface_auto_scan(self, kps7):
        """
        Automatic stability-based 2-of-3 or 3-of-3 face capture in Tri-Face mode!
        If fingers cover 1 of the 3 visible faces, automatically skips the occluded face
        and captures the 2 clean faces with mathematically exact 3D canonical orientation.
        """
        if not self.auto_scan_mode or self.calibrate_mode:
            self._triface_stable_frames = 0
            return

        topo = self._triface_topo
        if not topo or not topo.get('ok'):
            self._triface_stable_frames = 0
            self._triface_prev_kps7 = None
            return

        cap_slots = topo.get('capture_slots', [])
        full_faces = topo.get('faces', {})
        if len(cap_slots) < 2:
            self._triface_stable_frames = 0
            return

        new_or_better = [
            s for s in cap_slots
            if (
                full_faces[s] not in self._captured_raw_bgr
                or self.triface_quality.get(s, 0.0) > self._face_capture_quality.get(full_faces[s], 0.0) + 0.15
            )
        ]
        if not new_or_better:
            self._triface_stable_frames = 0
            return

        if time.time() - self._triface_last_auto_ts < 1.1:
            self._triface_stable_frames = 0
            return

        sig = tuple((s, full_faces[s]) for s in cap_slots)
        if self._triface_prev_kps7 is not None and sig == self._triface_stable_sig:
            kp_shift = float(np.mean(np.linalg.norm(kps7 - self._triface_prev_kps7, axis=1)))
            if kp_shift < 10.0:
                self._triface_stable_frames += 1
            else:
                self._triface_stable_frames = 1
        else:
            self._triface_stable_frames = 1
            self._triface_stable_sig = sig
        self._triface_prev_kps7 = kps7.copy()

        target = 7  # ~0.28s steady hold
        if self._triface_stable_frames < target:
            return

        self._triface_stable_frames = 0
        self._triface_last_auto_ts = time.time()
        res = self._capture_triface_locked(auto_triggered=True)
        if not res.get('ok'):
            return

        self._auto_event_seq += 1
        self._auto_events.append({
            'seq': self._auto_event_seq,
            'mode': 'triface',
            'faces': res['faces'],
            'skipped_slots': res.get('skipped_slots', []),
            'note': res.get('note', ''),
            'raw_faces_count': res['raw_faces_count'],
            'texture_version': res['texture_version'],
        })
        if len(self._auto_events) > 20:
            self._auto_events.pop(0)

    def _draw_triface_overlay(self, vis, kps7):
        """Draw 7-vertex isometric wireframe, per-face occlusion color coding, and auto-lock bar."""
        pts = kps7.astype(np.int32)
        topo = self._triface_topo or {}
        cap_slots = set(topo.get('capture_slots', []))
        wire_col = (70, 240, 120) if topo.get('ok') else (50, 200, 255)
        for a, b in TRIFACE_WIRE_EDGES:
            cv2.line(vis, tuple(pts[a]), tuple(pts[b]), wire_col, 2, cv2.LINE_AA)

        step = WARP_SIZE / 3.0
        centers_w = np.array(
            [[[(c + 0.5) * step, (r + 0.5) * step]] for r in range(3) for c in range(3)],
            dtype=np.float32,
        )
        for slot_name, idxs in TRIFACE_INDICES.items():
            q = kps7[idxs].astype(np.float32)
            is_clean = self.triface_clean.get(slot_name, False)
            slot_col = (70, 240, 120) if (is_clean and slot_name in cap_slots) else (
                (60, 165, 255) if not is_clean else (180, 195, 215)
            )
            H_inv = cv2.getPerspectiveTransform(DST_QUAD, q)
            for i in (1, 2):
                lv = np.array([[[i * step, 0]], [[i * step, WARP_SIZE]]], dtype=np.float32)
                lh = np.array([[[0, i * step]], [[WARP_SIZE, i * step]]], dtype=np.float32)
                pv = cv2.perspectiveTransform(lv, H_inv).reshape(-1, 2).astype(np.int32)
                ph = cv2.perspectiveTransform(lh, H_inv).reshape(-1, 2).astype(np.int32)
                cv2.line(vis, tuple(pv[0]), tuple(pv[1]), slot_col, 1, cv2.LINE_AA)
                cv2.line(vis, tuple(ph[0]), tuple(ph[1]), slot_col, 1, cv2.LINE_AA)

            c_img = cv2.perspectiveTransform(centers_w, H_inv).reshape(-1, 2).astype(np.int32)
            cols_9 = self.triface_preview_colors.get(slot_name, ['white'] * 9)
            for idx, (cx, cy) in enumerate(c_img):
                bgr = COLOR_BGR_DISPLAY.get(cols_9[idx], (180, 180, 180))
                r_dot = 7 if idx == 4 else 5
                cv2.circle(vis, (int(cx), int(cy)), r_dot + 2, (15, 23, 42), -1, cv2.LINE_AA)
                cv2.circle(vis, (int(cx), int(cy)), r_dot, bgr, -1, cv2.LINE_AA)

            if not is_clean:
                cx, cy = int(c_img[4][0]), int(c_img[4][1])
                cv2.putText(vis, 'SKIP', (cx - 20, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 140, 255), 2, cv2.LINE_AA)

        kp_cols = [
            (255, 255, 255), (50, 60, 245), (60, 235, 90), (245, 130, 40),
            (30, 225, 250), (235, 70, 220), (245, 220, 50),
        ]
        for k in range(7):
            cv2.circle(vis, (int(pts[k, 0]), int(pts[k, 1])), 5, kp_cols[k], -1, cv2.LINE_AA)

        if self.auto_scan_mode and self._triface_stable_frames > 0:
            prog = min(1.0, self._triface_stable_frames / 7.0)
            bx1, bx2 = int(min(pts[:, 0])), int(max(pts[:, 0]))
            by = max(48, int(min(pts[:, 1])) - 10)
            cv2.rectangle(vis, (bx1, by - 7), (bx2, by), (30, 40, 60), -1)
            cv2.rectangle(vis, (bx1, by - 7), (bx1 + int((bx2 - bx1) * prog), by), (80, 240, 130), -1)

        tf = topo.get('faces', self.triface_faces) if topo.get('ok') else self.triface_faces
        t_tag = f"{tf.get('top') or '?'}{'' if self.triface_clean.get('top') else '*'}"
        l_tag = f"{tf.get('left') or '?'}{'' if self.triface_clean.get('left') else '*'}"
        r_tag = f"{tf.get('right') or '?'}{'' if self.triface_clean.get('right') else '*'}"
        n_clean = len(cap_slots)
        badge = f"3D({n_clean} OK): T={t_tag} L={l_tag} R={r_tag}"
        cv2.rectangle(vis, (12, 12), (285, 42), (15, 23, 42), -1)
        cv2.rectangle(vis, (12, 12), (285, 42), wire_col, 1)
        cv2.putText(vis, badge, (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, wire_col, 2, cv2.LINE_AA)
        return vis

    def _draw_triface_warped_collage(self, warped_dict):
        """Render all 3 rectified faces (TOP / LEFT / RIGHT) into one 240x240 preview."""
        canvas = np.full((WARP_SIZE, WARP_SIZE, 3), (15, 23, 42), dtype=np.uint8)
        half = WARP_SIZE // 2  # 120x120 tiles in L-shaped 2x2 grid: TOP(0,0), LEFT(1,0), RIGHT(1,1)
        positions = [('top', 0, 0), ('left', half, 0), ('right', half, half)]
        for slot_name, y0, x0 in positions:
            w_img = warped_dict.get(slot_name)
            if w_img is None:
                continue
            small = cv2.resize(w_img, (half, half))
            # Draw 3x3 grid + color dots
            s = half // 3
            for i in (1, 2):
                cv2.line(small, (i * s, 0), (i * s, half), (15, 23, 42), 1)
                cv2.line(small, (0, i * s), (half, i * s), (15, 23, 42), 1)
            cols_9 = self.triface_preview_colors.get(slot_name, ['white'] * 9)
            for idx, cname in enumerate(cols_9):
                r, c = divmod(idx, 3)
                bgr = COLOR_BGR_DISPLAY.get(cname, (180, 180, 180))
                cv2.circle(small, (c * s + s // 2, r * s + s // 2), 5, (15, 23, 42), -1)
                cv2.circle(small, (c * s + s // 2, r * s + s // 2), 4, bgr, -1)
            canvas[y0:y0 + half, x0:x0 + half] = small
            cv2.rectangle(canvas, (x0, y0), (x0 + half - 1, y0 + half - 1), (80, 120, 180), 1)
        # Put 3-face summary tag in top-right quadrant (0, half)
        cv2.putText(canvas, '3-FACE', (half + 22, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 235, 160), 2, cv2.LINE_AA)
        cv2.putText(canvas, 'HOMOGRAPHY', (half + 8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (147, 197, 253), 1, cv2.LINE_AA)
        return canvas

    def _draw_overlay(self, frame, contours, quad, reconstructed_center):
        vis = frame.copy()

        # Draw optical flow motion arrows when moving
        if self.show_cv_overlay and self._live_flow_segments and self.detector_mode != 'triface':
            for (p0, p1) in self._live_flow_segments:
                cv2.arrowedLine(vis, p0, p1, (255, 220, 40), 2, tipLength=0.35)

        if self.detector_mode == 'triface' and self._latest_kps7 is not None:
            vis = self._draw_triface_overlay(vis, self._latest_kps7)
        elif quad is not None:
            # Draw outer Homography quadrilateral + 3x3 perspective grid
            pts = quad.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (80, 240, 110), 2, cv2.LINE_AA)

            if self.detector_mode == 'yolo' and len(contours) != 9:
                # Project 3x3 grid and color badges from rectified space back onto the real cube
                H_inv = cv2.getPerspectiveTransform(DST_QUAD, quad)
                step = WARP_SIZE / 3.0
                for i in (1, 2):
                    line_v = np.array([[[i * step, 0]], [[i * step, WARP_SIZE]]], dtype=np.float32)
                    line_h = np.array([[[0, i * step]], [[WARP_SIZE, i * step]]], dtype=np.float32)
                    pv = cv2.perspectiveTransform(line_v, H_inv).reshape(-1, 2).astype(np.int32)
                    ph = cv2.perspectiveTransform(line_h, H_inv).reshape(-1, 2).astype(np.int32)
                    cv2.line(vis, tuple(pv[0]), tuple(pv[1]), (60, 220, 100), 1, cv2.LINE_AA)
                    cv2.line(vis, tuple(ph[0]), tuple(ph[1]), (60, 220, 100), 1, cv2.LINE_AA)

                # Draw 4 YOLO keypoints (TL=red, TR=green, BR=blue, BL=yellow)
                kp_cols = [(50, 60, 245), (60, 235, 90), (245, 110, 40), (30, 225, 250)]
                for k in range(4):
                    cv2.circle(vis, (int(quad[k, 0]), int(quad[k, 1])), 5, kp_cols[k], -1, cv2.LINE_AA)
                # Subtle cyan markers on the 4 refined internal 3x3 seam intersections (16-pt sub-pixel lock)
                if self._latest_pts16 is not None and len(self._latest_pts16) == 16:
                    for idx16 in (5, 6, 9, 10):
                        px, py = int(self._latest_pts16[idx16, 0]), int(self._latest_pts16[idx16, 1])
                        cv2.circle(vis, (px, py), 3, (255, 230, 90), -1, cv2.LINE_AA)

                if not self.calibrate_mode:
                    centers_w = np.array(
                        [[[(c + 0.5) * step, (r + 0.5) * step]] for r in range(3) for c in range(3)],
                        dtype=np.float32,
                    )
                    centers_img = cv2.perspectiveTransform(centers_w, H_inv).reshape(-1, 2).astype(np.int32)
                    for idx, (cx, cy) in enumerate(centers_img):
                        cname = self.preview_colors[idx]
                        badge_bgr = COLOR_BGR_DISPLAY.get(cname, (180, 180, 180))
                        cv2.circle(vis, (int(cx), int(cy)), 7, (15, 23, 42), -1, cv2.LINE_AA)
                        cv2.circle(vis, (int(cx), int(cy)), 5, badge_bgr, -1, cv2.LINE_AA)
                else:
                    center_w = np.array([[[WARP_SIZE / 2.0, WARP_SIZE / 2.0]]], dtype=np.float32)
                    c_img = cv2.perspectiveTransform(center_w, H_inv).reshape(2).astype(np.int32)
                    cv2.circle(vis, (int(c_img[0]), int(c_img[1])), 18, (255, 220, 40), 3, cv2.LINE_AA)
            elif len(contours) == 9:
                if self.calibrate_mode:
                    (x, y, w, h) = contours[4]
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 220, 40), 3)
                else:
                    for idx, (x, y, w, h) in enumerate(contours):
                        box_color = (255, 210, 40) if (idx == 4 and reconstructed_center) else STICKER_CONTOUR_COLOR
                        cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, 2)
                        cname = self.preview_colors[idx]
                        badge_bgr = COLOR_BGR_DISPLAY.get(cname, (180, 180, 180))
                        cv2.rectangle(vis, (x + 3, y + 3), (x + 15, y + 15), (20, 20, 20), -1)
                        cv2.rectangle(vis, (x + 4, y + 4), (x + 14, y + 14), badge_bgr, -1)

            # Auto-scan stability lock progress bar above quad
            if not self.calibrate_mode and self.auto_scan_mode and self._stable_frames > 0:
                prog = min(1.0, self._stable_frames / float(self._stable_target_frames))
                bx1 = int(min(quad[:, 0]))
                bx2 = int(max(quad[:, 0]))
                by = max(12, int(min(quad[:, 1])) - 12)
                cv2.rectangle(vis, (bx1, by - 6), (bx2, by), (30, 40, 60), -1)
                fill_x = bx1 + int((bx2 - bx1) * prog)
                cv2.rectangle(vis, (bx1, by - 6), (fill_x, by), (110, 235, 130), -1)
        else:
            fh, fw = vis.shape[:2]
            size = 210
            x1, y1 = (fw - size) // 2, (fh - size) // 2
            x2, y2 = x1 + size, y1 + size
            corner = 24
            guide_color = (160, 175, 195)
            for (px, py, dx, dy) in [
                (x1, y1,  1,  1),
                (x2, y1, -1,  1),
                (x1, y2,  1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(vis, (px, py), (px + dx * corner, py), guide_color, 2)
                cv2.line(vis, (px, py), (px, py + dy * corner), guide_color, 2)
        # Draw 3D AR wireframe, RGB axes, and animated move arrow (Track A2 Closed-Loop Coach OR legacy AR Guide)
        if self.coach.active and self.latest_pose and self.latest_pose.get('ok'):
            vis = draw_ar_overlay(
                vis,
                self.latest_pose,
                self.coach.current_notation,
                self.coach.step_index,
                len(self.coach.planned_moves),
                self._cam_K,
                self._cam_dist,
                visible_face=self.coach.visible_face,
                in_plane_rot=self.coach.visible_rot,
                match_info=self.coach.last_info,
                step_completed_flash=(time.time() < self.coach.flash_until),
                flash_kind=self.coach.flash_kind,
            )
        elif self.ar_guide.active and self.latest_pose and self.latest_pose.get('ok'):
            vis_face = COLOR_TO_FACE.get(self.preview_colors[4], 'F')
            vis = draw_ar_overlay(
                vis,
                self.latest_pose,
                self.ar_guide.current_notation,
                self.ar_guide.step_index,
                len(self.ar_guide.moves),
                self._cam_K,
                self._cam_dist,
                visible_face=vis_face,
                match_info=self.ar_guide.last_match_info,
                step_completed_flash=(time.time() < self.ar_guide.flash_until),
            )

        # Draw brief emerald border flash + badge on Digital Twin detected move
        if self.live_tracker.active and time.time() < self.live_tracker.flash_until:
            fh, fw = vis.shape[:2]
            cv2.rectangle(vis, (5, 5), (fw - 6, fh - 6), (80, 240, 140), 8)
            if self.live_tracker.history:
                last_mv = self.live_tracker.history[-1]['move']
                cv2.rectangle(vis, (14, 14), (175, 52), (15, 23, 42), -1)
                cv2.rectangle(vis, (14, 14), (175, 52), (80, 240, 140), 2)
                cv2.putText(vis, f'SYNC: {last_mv}', (24, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (110, 255, 160), 2, cv2.LINE_AA)

        # Draw brief emerald border flash on successful auto-capture
        if time.time() < self._capture_flash_until:
            fh, fw = vis.shape[:2]
            cv2.rectangle(vis, (4, 4), (fw - 5, fh - 5), (80, 235, 130), 8)

        return vis

    def _draw_warped_overlay(self, warped):
        vis = warped.copy()
        step = WARP_SIZE // 3
        for i in range(1, 3):
            cv2.line(vis, (i * step, 0), (i * step, WARP_SIZE), (15, 23, 42), 2)
            cv2.line(vis, (0, i * step), (WARP_SIZE, i * step), (15, 23, 42), 2)
        for idx, cname in enumerate(self.preview_colors):
            r, c = divmod(idx, 3)
            cx = c * step + step // 2
            cy = r * step + step // 2
            bgr = COLOR_BGR_DISPLAY.get(cname, (180, 180, 180))
            cv2.circle(vis, (cx, cy), 10, (15, 23, 42), -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 8, bgr, -1, cv2.LINE_AA)
        return vis

    def _loop(self):
        cam = self._open_camera()
        with self._lock:
            self._cam = cam
            if cam is None:
                self.camera_ok = False
                self.camera_error = f'无法打开摄像头 /dev/video{self.camera_index}（可能正被其他程序占用）'
                self._running = False
                return
            self.camera_ok = True
            self.camera_error = None

        while True:
            with self._lock:
                if not self._running:
                    break
            try:
                ok, frame = cam.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                t0 = time.perf_counter()

                with self._lock:
                    mode = self.detector_mode
                    was_tracking = self._tracked_quad is not None

                contours = []
                reconstructed = False
                warped = None
                quad = None
                kps7 = None
                triface_warped = None
                conf = 0.0

                if mode == 'triface' and self.triface_available and not self.calibrate_mode:
                    triface_warped, kps7, conf = self._detect_with_triface_yolo(frame, conf_thresh=0.45)
                elif mode == 'yolo' and self.yolo_available:
                    thresh = 0.36 if was_tracking else 0.46
                    warped, quad, conf = self._detect_with_yolo(frame, conf_thresh=thresh)
                else:
                    blurred = cv2.blur(gray, (3, 3))
                    canny = cv2.Canny(blurred, 30, 60, 3)
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
                    dilated = cv2.dilate(canny, kernel)
                    contours, reconstructed = self._find_contours(dilated)
                    if len(contours) == 9:
                        warped, quad = self._compute_homography_warp(frame, contours)

                # Pillar 1: 16-pt Sub-pixel Internal Grid Refinement (sharpens corners & 3D PnP!)
                pts16_img = None
                if quad is not None and warped is not None and not self.calibrate_mode:
                    g16 = refine_cube_grid_16pt(frame, quad, warped=warped)
                    if g16.get('ok'):
                        pts16_img = g16['pts16_img']
                        quad = g16['refined_quad']
                        H_ref = cv2.getPerspectiveTransform(quad, DST_QUAD)
                        warped = cv2.warpPerspective(frame, H_ref, (WARP_SIZE, WARP_SIZE))

                # Pillar 3: ConvNeXt-Tiny 3x3 RoIAlign color + validity inference outside lock!
                neural_pred = None
                if warped is not None and self._roi_net is not None and not self.calibrate_mode:
                    try:
                        cand_pred = self._roi_net.predict_one(warped)
                        if cand_pred['valid_prob'] < 0.45:
                            # Secondary neural anti-FP firewall (rejects faces / occluded / blurred frames)
                            warped = None
                            quad = None
                            pts16_img = None
                        else:
                            neural_pred = cand_pred
                    except Exception:
                        neural_pred = None

                detect_ms = (time.perf_counter() - t0) * 1000.0

                with self._lock:
                    self._latest_frame = frame
                    self._latest_contours = contours
                    self.reconstructed_center = reconstructed
                    self.yolo_conf = conf
                    self.detect_latency_ms = detect_ms

                    # === Branch A: 7-Keypoint 3-Face Occlusion-Aware Auto-Scan ===
                    if mode == 'triface' and self.triface_available and not self.calibrate_mode:
                        self._latest_kps7 = kps7
                        self._latest_quad = None
                        if kps7 is not None and triface_warped is not None:
                            self.detected = True
                            self._latest_triface_warped = triface_warped
                            self.latest_pose = estimate_triface_pose_7pt(kps7, self._cam_K, self._cam_dist)

                            for slot_name in ('top', 'left', 'right'):
                                w_img = triface_warped[slot_name]
                                self._texture_pool.push(f'tri_{slot_name}', w_img)
                                bgrs_9 = [self._extract_warped_cell_bgr(w_img, i, False) for i in range(9)]
                                cols_9 = [color_detector.get_closest_color(b)['color_name'] for b in bgrs_9]
                                occ = assess_face_occlusion(w_img, bgrs_9, color_detector)
                                self.triface_preview_bgrs[slot_name] = bgrs_9
                                self.triface_preview_colors[slot_name] = cols_9
                                self.triface_clean[slot_name] = occ['clean']
                                self.triface_quality[slot_name] = occ['quality']

                            t_f = COLOR_TO_FACE.get(self.triface_preview_colors['top'][4])
                            l_f = COLOR_TO_FACE.get(self.triface_preview_colors['left'][4])
                            r_f = COLOR_TO_FACE.get(self.triface_preview_colors['right'][4])
                            self.triface_faces = {'top': t_f, 'left': l_f, 'right': r_f}
                            topo = infer_triface_orientations_partial(
                                self.triface_faces, self.triface_clean, self.triface_quality
                            )
                            self._triface_topo = topo
                            self.triface_chirality_ok = bool(topo.get('ok'))
                            preview_slot = (topo.get('capture_slots') or ['top'])[0]
                            self.preview_colors = list(self.triface_preview_colors[preview_slot])

                            self._process_triface_auto_scan(kps7)

                            collage = self._draw_triface_warped_collage(triface_warped)
                            ok_w, buf_w = cv2.imencode('.jpg', collage, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                            if ok_w:
                                self._latest_warped_jpeg = buf_w.tobytes()
                        else:
                            self.detected = False
                            self.latest_pose = None
                            self.triface_chirality_ok = False
                            self._triface_topo = {'ok': False}
                            self._triface_stable_frames = 0
                            self._texture_pool.clear('tri_top')
                            self._texture_pool.clear('tri_left')
                            self._texture_pool.clear('tri_right')

                        vis = self._draw_overlay(frame, [], None, False)
                        ok_jpg, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ok_jpg:
                            self._latest_jpeg = buf.tobytes()
                        time.sleep(0.002)
                        continue

                    self._latest_kps7 = None

                    if quad is not None:
                        fh, fw = gray.shape[:2]
                        pad = 16
                        self._last_cube_bbox = (
                            max(0, int(quad[:, 0].min()) - pad),
                            max(0, int(quad[:, 1].min()) - pad),
                            min(fw, int(quad[:, 0].max()) + pad),
                            min(fh, int(quad[:, 1].max()) + pad),
                        )
                    self._update_optical_flow(gray, contours)

                    is_occluded_bridge = False
                    if quad is not None:
                        if self._tracked_quad is not None:
                            shift = float(np.mean(np.linalg.norm(quad - self._tracked_quad, axis=1)))
                            if shift < 35.0:
                                quad = (0.65 * quad + 0.35 * self._tracked_quad).astype(np.float32)
                        self._tracked_quad = quad.copy()
                        self._track_lost_frames = 0
                    elif self._tracked_quad is not None and self._track_lost_frames < self._max_track_hold_frames:
                        fdx, fdy = self._live_flow_vec
                        fh, fw = frame.shape[:2]
                        propagated = self._tracked_quad + np.array([[fdx, fdy]], dtype=np.float32)
                        propagated[:, 0] = np.clip(propagated[:, 0], 0, fw - 1)
                        propagated[:, 1] = np.clip(propagated[:, 1], 0, fh - 1)
                        self._tracked_quad = propagated
                        self._track_lost_frames += 1
                        quad = propagated
                        H_prop = cv2.getPerspectiveTransform(quad, DST_QUAD)
                        warped = cv2.warpPerspective(frame, H_prop, (WARP_SIZE, WARP_SIZE))
                        is_occluded_bridge = True
                    else:
                        self._tracked_quad = None
                        self._track_lost_frames = 0

                    if quad is not None and warped is not None:
                        self.detected = not is_occluded_bridge
                        self._latest_warped = warped
                        self._latest_quad = quad
                        self._latest_pts16 = pts16_img if not is_occluded_bridge else None
                        raw_pose = (
                            estimate_cube_pose_16pt(
                                pts16_img, self._cam_K, self._cam_dist, prev_R=self._se3_filter._R
                            )
                            if (pts16_img is not None and not is_occluded_bridge)
                            else estimate_cube_pose(quad, self._cam_K, self._cam_dist)
                        )
                        self.latest_pose = self._se3_filter.update(raw_pose)
                        if not self.calibrate_mode and not is_occluded_bridge:
                            self._update_preview(warped, reconstructed, neural_pred=neural_pred)
                            cur_fc = COLOR_TO_FACE.get(self.preview_colors[4])
                            if cur_fc:
                                self._texture_pool.push(f'single_{cur_fc}', warped)
                            if self.coach.active:
                                lp_9x6 = neural_pred['log_probs_9x6'] if neural_pred is not None else None
                                self.coach.update(warped, self.preview_colors, log_probs_9x6=lp_9x6)
                            elif self.live_tracker.active:
                                self.live_tracker.update(self.preview_colors, self.preview_raw_bgrs)
                            elif self.ar_guide.active:
                                self.ar_guide.check_completion(self.preview_colors)
                            else:
                                self._process_auto_scan(quad)
                        warped_vis = self._draw_warped_overlay(warped)
                        ok_w, buf_w = cv2.imencode('.jpg', warped_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok_w:
                            self._latest_warped_jpeg = buf_w.tobytes()
                    else:
                        self.detected = False
                        self._latest_quad = None
                        self._latest_pts16 = None
                        self.latest_pose = None
                        self._miss_frames += 1
                        if self._miss_frames > 3:
                            self._stable_frames = 0
                            self._steady_bgr_samples.clear()
                            self._steady_logit_samples.clear()
                            self._steady_embed_samples.clear()
                        if self._miss_frames > 12:
                            # User pulled cube away for >0.5s -> allow re-capturing same face if needed
                            self._last_captured_face = None
                            self._se3_filter.reset()

                    vis = self._draw_overlay(frame, contours, quad, reconstructed)
                    ok_jpg, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_jpg:
                        self._latest_jpeg = buf.tobytes()
            except Exception:
                import traceback
                traceback.print_exc()

            time.sleep(0.002)

        cam.release()
        with self._lock:
            self._cam = None
            self.camera_ok = False

    def get_jpeg_frame(self):
        with self._lock:
            return self._latest_jpeg

    def get_warped_jpeg(self):
        with self._lock:
            return self._latest_warped_jpeg

    def get_face_texture_jpeg(self, face_char):
        with self._lock:
            return self.face_textures_jpeg.get(face_char)

    def get_rpca_jpeg(self):
        with self._lock:
            return self._latest_rpca_jpeg

    def get_status(self):
        with self._lock:
            palette_hex = {}
            for name, bgr in color_detector.cube_color_palette.items():
                b, g, r = [int(v) for v in bgr]
                palette_hex[name] = f'#{r:02x}{g:02x}{b:02x}'

            calibrated_hex = {}
            for name, bgr in self.calibrated_colors.items():
                b, g, r = [int(v) for v in bgr]
                calibrated_hex[name] = f'#{r:02x}{g:02x}{b:02x}'

            return {
                'camera_ok': self.camera_ok,
                'camera_running': self._running,
                'camera_error': self.camera_error,
                'detected': self.detected,
                'reconstructed_center': self.reconstructed_center,
                'preview_colors': list(self.preview_colors),
                'has_saved_calibration': config.get_setting(CUBE_PALETTE) is not None,
                'palette': palette_hex,
                'calibrate_mode': self.calibrate_mode,
                'calibrate_order': CALIBRATION_ORDER,
                'calibrate_index': self.calibrate_index,
                'calibrate_target': (
                    CALIBRATION_ORDER[self.calibrate_index]
                    if self.calibrate_mode and self.calibrate_index < len(CALIBRATION_ORDER)
                    else None
                ),
                'calibrated_colors': calibrated_hex,
                # Phase 1 + 2 + YOLO + 7-kp Tri-Face + Real UV Texture telemetry
                'detector_mode': self.detector_mode,
                'yolo_available': self.yolo_available,
                'triface_available': self.triface_available,
                'neural_color_available': self.neural_color_available,
                'neural_valid_prob': round(self.latest_neural_valid_prob, 3),
                'has_rpca_preview': self._latest_rpca_jpeg is not None,
                'latest_glare_removed': self.latest_glare_removed,
                'latest_gain_stats': self.latest_gain_stats,
                **(self._roi_net.tta.get_status() if self._roi_net is not None else {'tta_active': False, 'tta_adapted_cubes': 0, 'tta_pseudo_labels': 0}),
                'triface_chirality_ok': self.triface_chirality_ok,
                'triface_faces': dict(self._triface_topo.get('faces', self.triface_faces) if self._triface_topo.get('ok') else self.triface_faces),
                'triface_clean': dict(self.triface_clean),
                'triface_capture_slots': list(self._triface_topo.get('capture_slots', [])),
                'triface_skipped_slots': list(self._triface_topo.get('skipped_slots', [])),
                'triface_stability_progress': round(min(1.0, self._triface_stable_frames / 7.0), 2),
                'captured_textures': sorted(self.face_textures_jpeg.keys()),
                'texture_version': self.texture_version,
                'yolo_conf': round(self.yolo_conf, 2),
                'detect_latency_ms': round(self.detect_latency_ms, 1),
                'has_camera_calib': self.has_camera_calib,
                'pose': (
                    {
                        'euler_deg': self.latest_pose['euler_deg'],
                        'distance_cm': self.latest_pose['distance_cm'],
                        'reproj_err_px': self.latest_pose['reproj_err_px'],
                        'num_points': self.latest_pose.get('num_points', 4),
                        'se3_filtered': bool(self.latest_pose.get('se3_filtered', False)),
                    }
                    if self.latest_pose and self.latest_pose.get('ok')
                    else None
                ),
                'ar_active': self.ar_guide.active,
                'ar_step_index': self.ar_guide.step_index,
                'ar_notation': self.ar_guide.current_notation,
                'ar_step_event_seq': self.ar_guide.step_event_seq,
                'ar_match_info': self.ar_guide.last_match_info,
                **self.coach.get_status(),
                **self.live_tracker.get_status(),
                'auto_scan_mode': self.auto_scan_mode,
                'stability_progress': round(min(1.0, self._stable_frames / float(self._stable_target_frames)), 2),
                'last_flow_dir': self.last_flow_dir,
                'last_flow_dir_zh': FLOW_DIR_ZH.get(self.last_flow_dir, FLOW_DIR_ZH[None]),
                'acc_flow': [round(self._acc_flow_dx, 1), round(self._acc_flow_dy, 1)],
                'last_captured_face': self._last_captured_face,
                'raw_faces_count': len(self._captured_raw_bgr),
                'raw_faces': sorted(self._captured_raw_bgr.keys()),
                'auto_event_seq': self._auto_event_seq,
                'auto_events': list(self._auto_events[-6:]),
            }

    def start_live_track(self, state54):
        with self._lock:
            self.ar_guide.stop()
            res = self.live_tracker.start(state54)
        status = self.get_status()
        status['ok'] = res['ok']
        if not res['ok']:
            status['error'] = res['error']
        return status

    def sync_live_track(self, state54):
        with self._lock:
            self.live_tracker.sync_state(state54)
        return self.get_status()

    def stop_live_track(self):
        with self._lock:
            self.live_tracker.stop()
        return self.get_status()

    def start_ar_guide(self, base_state, moves, step_index=0):
        with self._lock:
            self.ar_guide.start(base_state, moves, step_index)
        return self.get_status()

    def sync_ar_step(self, step_index):
        with self._lock:
            self.ar_guide.sync_step(step_index)
        return self.get_status()

    def stop_ar_guide(self):
        with self._lock:
            self.ar_guide.stop()
        return self.get_status()

    def start_coach(self, base_state, moves, step_index=0, solver_method='lbl', stages=None):
        with self._lock:
            self.ar_guide.stop()
            self.live_tracker.stop()
            res = self.coach.start(base_state, moves, step_index=step_index, solver_method=solver_method, stages=stages)
        st = self.get_status()
        st['ok'] = res.get('ok', False)
        if not res.get('ok'):
            st['error'] = res.get('error', '')
        return st

    def sync_coach(self, base_state, moves, step_index, solver_method=None, stages=None):
        with self._lock:
            self.coach.sync_step(base_state, moves, step_index, solver_method=solver_method, stages=stages)
        return self.get_status()

    def stop_coach(self):
        with self._lock:
            self.coach.stop()
        return self.get_status()

    def set_auto_scan(self, enabled):
        with self._lock:
            self.auto_scan_mode = bool(enabled)
            self._stable_frames = 0
            self._acc_flow_dx = 0.0
            self._acc_flow_dy = 0.0
            self.last_flow_dir = None
        return self.get_status()

    def reset_scan_session(self):
        with self._lock:
            self._last_captured_face = None
            self._first_face_anchored = False
            self._captured_raw_bgr.clear()
            self._captured_neural_logits.clear()
            self._captured_neural_embeds.clear()
            self._captured_colors.clear()
            self._captured_unrotated.clear()
            self._face_textures_bgr.clear()
            self.face_textures_jpeg.clear()
            self._latest_rpca_jpeg = None
            self.latest_glare_removed = 0.0
            self.latest_gain_stats = None
            self._face_capture_quality.clear()
            self._last_single_auto_ts.clear()
            self._suspect_face = None
            self._steady_bgr_samples.clear()
            self._steady_logit_samples.clear()
            self._steady_embed_samples.clear()
            self._se3_filter.reset()
            self._triface_stable_frames = 0
            self._triface_prev_kps7 = None
            self._triface_stable_sig = None
            self._texture_pool.clear()
            self.texture_version += 1
            self._acc_flow_dx = 0.0
            self._acc_flow_dy = 0.0
            self.last_flow_dir = None
            self._stable_frames = 0
        return self.get_status()

    def capture_face(self):
        with self._lock:
            if self.detector_mode == 'triface':
                return self._capture_triface_locked()
            if not self.detected:
                return {'ok': False, 'error': '当前画面未锁定到魔方 9 宫格，请将魔方正对摄像头并保持稳定。'}
            stickers = list(self.preview_colors)
            raw_bgrs = list(self.preview_raw_bgrs)
            center_color = stickers[4]
            face_char = COLOR_TO_FACE.get(center_color)
            if face_char:
                self._captured_raw_bgr[face_char] = raw_bgrs
                if self.preview_neural_logits is not None:
                    self._captured_neural_logits[face_char] = self.preview_neural_logits.copy()
                if self.preview_neural_embeds is not None:
                    self._captured_neural_embeds[face_char] = self.preview_neural_embeds.copy()
                self._captured_colors[face_char] = stickers
                fused_tex = self._get_fused_or(f'single_{face_char}', self._latest_warped)
                self._store_canonical_face_texture(face_char, fused_tex, rot_cw90=0)
                self._texture_pool.clear(f'single_{face_char}')
                self._last_captured_face = face_char
                self._first_face_anchored = True
                self._acc_flow_dx = 0.0
                self._acc_flow_dy = 0.0
                self.last_flow_dir = None
                self._capture_flash_until = time.time() + 0.45
            return {
                'ok': True,
                'mode': 'single',
                'center_color': center_color,
                'face': face_char,
                'stickers': stickers,
                'reconstructed_center': self.reconstructed_center,
                'raw_faces_count': len(self._captured_raw_bgr),
                'texture_version': self.texture_version,
            }

    def capture_triface(self):
        with self._lock:
            return self._capture_triface_locked()

    def _capture_triface_locked(self, auto_triggered=False):
        """Capture all unoccluded visible faces (2-of-3 or 3-of-3) with multi-frame de-glare fusion + 3D chirality."""
        if not self.detected or not self._latest_triface_warped:
            return {'ok': False, 'error': '未锁定到 3 面斜角魔方，请将魔方斜举并保持稳定。'}

        topo = infer_triface_orientations_partial(
            self.triface_faces, self.triface_clean, self.triface_quality
        )
        if not topo.get('ok'):
            return {'ok': False, 'error': topo.get('error', '至少需要 2 个未被手遮挡的相邻面')}

        cap_slots = topo['capture_slots']
        skipped_slots = topo.get('skipped_slots', [])
        full_faces = topo['faces']
        captured_list = []

        for slot_name in cap_slots:
            face_char = full_faces[slot_name]
            rot_cw90 = topo['rotations'][slot_name]
            fused_tex = self._get_fused_or(f'tri_{slot_name}', self._latest_triface_warped[slot_name])

            raw_bgrs = [self._extract_warped_cell_bgr(fused_tex, i, False) for i in range(9)]
            if self._roi_net is not None:
                try:
                    np_tri = self._roi_net.predict_one(fused_tex)
                    stickers = list(np_tri['colors_9'])
                    tri_logits = np.asarray(rotate_grid_3x3(list(np_tri['logits_9x6']), rot_cw90), dtype=np.float32)
                    self._captured_neural_logits[face_char] = tri_logits
                except Exception:
                    stickers = [color_detector.get_closest_color(b)['color_name'] for b in raw_bgrs]
            else:
                stickers = [color_detector.get_closest_color(b)['color_name'] for b in raw_bgrs]

            oriented_bgrs = rotate_grid_3x3(raw_bgrs, rot_cw90)
            oriented_stickers = rotate_grid_3x3(stickers, rot_cw90)
            self._captured_raw_bgr[face_char] = oriented_bgrs
            self._captured_colors[face_char] = oriented_stickers
            self._face_capture_quality[face_char] = self.triface_quality.get(slot_name, 0.8)
            self._store_canonical_face_texture(face_char, fused_tex, rot_cw90=rot_cw90)
            self._texture_pool.clear(f'tri_{slot_name}')
            captured_list.append({
                'slot': slot_name,
                'face': face_char,
                'rot_cw90': rot_cw90,
                'stickers': oriented_stickers,
            })

        self._capture_flash_until = time.time() + 0.55
        slot_zh = {'top': '顶面', 'left': '左面', 'right': '右面'}
        cap_desc = '+'.join(f"{c['face']}" for c in captured_list)
        if skipped_slots:
            skip_desc = '、'.join(slot_zh.get(s, s) for s in skipped_slots)
            note = f"💎 已自动录入无遮挡的 {len(captured_list)} 面（{cap_desc}），自动跳过被手遮挡的{skip_desc}！"
        else:
            note = f"💎 已自动录入全部 3 面（{cap_desc}）+ 多帧去反光 UV 贴图！"

        return {
            'ok': True,
            'mode': 'triface',
            'auto': auto_triggered,
            'faces': captured_list,
            'skipped_slots': skipped_slots,
            'note': note,
            'raw_faces_count': len(self._captured_raw_bgr),
            'texture_version': self.texture_version,
        }

    def get_raw_bgr_snapshot(self):
        with self._lock:
            return {k: list(v) for k, v in self._captured_raw_bgr.items()}

    def get_neural_logits_snapshot(self):
        with self._lock:
            return {k: v.copy() for k, v in self._captured_neural_logits.items()}

    def get_neural_embeds_snapshot(self):
        with self._lock:
            return {k: v.copy() for k, v in self._captured_neural_embeds.items()}

    def apply_multiview_gain_compensation(self, solved_state54):
        """Harmonize exposure & white balance across all 6 RPCA Albedo textures using solved 54 labels."""
        with self._lock:
            if len(self._face_textures_bgr) < 6:
                return {'ok': False}
            comp_tex, gains_dict, stats = compensate_multiview_gain(self._face_textures_bgr, solved_state54)
            if not stats.get('ok'):
                return stats
            for f, img in comp_tex.items():
                self._face_textures_bgr[f] = img
                ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    self.face_textures_jpeg[f] = buf.tobytes()
            self.texture_version += 1
            self.latest_gain_stats = stats
            return {**stats, 'gains': gains_dict}

    def adapt_tta_from_verified_cube(self, embeds_by_face, solved_state54, face_rotations=None):
        """Trigger zero-annotation Group-Theory Self-Supervised TTA from a verified 54-sticker solve."""
        if self._roi_net is None:
            return False
        with self._lock:
            return self._roi_net.tta.adapt_from_verified_cube(
                embeds_by_face, solved_state54, face_rotations=face_rotations
            )

    def reset_tta(self):
        with self._lock:
            if self._roi_net is not None:
                self._roi_net.tta.reset()
        return self.get_status()

    def set_suspect_face(self, face_char):
        with self._lock:
            self._suspect_face = face_char

    def run_global_color_optimization(self, use_white_balance=True):
        raw_copy = self.get_raw_bgr_snapshot()
        return solve_global_colors(raw_copy, use_white_balance=use_white_balance)

    def start_calibration(self):
        with self._lock:
            self.calibrate_mode = True
            self.calibrate_index = 0
            self.calibrated_colors = {}
        return self.get_status()

    def cancel_calibration(self):
        with self._lock:
            self.calibrate_mode = False
            self.calibrate_index = 0
            self.calibrated_colors = {}
        return self.get_status()

    def sample_calibration(self):
        with self._lock:
            if not self.calibrate_mode:
                return {'ok': False, 'error': '当前未处于校准模式'}
            if not self.detected or self._latest_warped is None:
                return {'ok': False, 'error': '未检测到魔方，请将对应颜色的中心块对准镜头后再采样'}
            if self.calibrate_index >= len(CALIBRATION_ORDER):
                return {'ok': False, 'error': '已完成全部 6 色校准'}

            target_color = CALIBRATION_ORDER[self.calibrate_index]
            avg_bgr = self._extract_warped_cell_bgr(
                self._latest_warped,
                4,
                self.reconstructed_center,
            )
            self.calibrated_colors[target_color] = tuple(int(round(v)) for v in avg_bgr)
            self.calibrate_index += 1

            finished = self.calibrate_index >= len(CALIBRATION_ORDER)
            if finished:
                color_detector.set_cube_color_pallete(self.calibrated_colors)
                config.set_setting(CUBE_PALETTE, color_detector.cube_color_palette)
                self.calibrate_mode = False
                self._average_sticker_colors.clear()

        status = self.get_status()
        status['ok'] = True
        status['finished'] = finished
        status['sampled_color'] = target_color
        return status

    def reset_calibration(self):
        with self._lock:
            default_palette = dict(color_detector.prominent_color_palette)
            color_detector.set_cube_color_pallete(default_palette)
            if CUBE_PALETTE in config.settings:
                del config.settings[CUBE_PALETTE]
                with open(config.settings_file, 'w') as f:
                    json.dump(config.settings, f)
            self._average_sticker_colors.clear()
        return self.get_status()
