#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pillar 1 — 3D Geometry CV Module:
  1. Sub-Pixel 16-Point Internal 3x3 Grid Refinement (`refine_cube_grid_16pt`):
       Warps a padded 280x280 ROI around YOLO's 4-corner quad (cube nominal [20..260]),
       detects the 4 internal seam lines (x=100,180; y=100,180) using a unimodal
       dark-valley + Gaussian-merged color-edge peak detector with parabolic sub-pixel
       interpolation & trimmed line fitting, plus direct outer-bezel refinement, to
       recover all 16 physical 3D-2D correspondences for 16-pt Levenberg-Marquardt PnP.
  2. Velocity-Filtered Lie-Group SE(3) Pose Filter (`SE3PoseFilter`):
       One-Euro Filter lifted to SO(3) x R^3: low-pass filters signed tangent-space
       angular/linear velocity FIRST (canceling zero-mean frame jitter while preserving
       true motion speed), then applies adaptive geodesic update on SO(3).
"""

import math
import time
import cv2
import numpy as np

from ar_guide import CUBE_HALF_MM, estimate_cube_pose

WARP_SIZE = 240
PAD_PX = 24
PAD_SIZE = WARP_SIZE + 2 * PAD_PX  # 288x288 padded workspace

DST_QUAD = np.array(
    [[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]],
    dtype=np.float32,
)
DST_QUAD_PAD = np.array(
    [
        [PAD_PX, PAD_PX],
        [PAD_PX + WARP_SIZE, PAD_PX],
        [PAD_PX + WARP_SIZE, PAD_PX + WARP_SIZE],
        [PAD_PX, PAD_PX + WARP_SIZE],
    ],
    dtype=np.float32,
)

# Exact 16-point 3D physical coordinates (4x4 grid on front face z=0, in mm)
_GRID_COORDS_MM = np.linspace(-CUBE_HALF_MM, CUBE_HALF_MM, 4, dtype=np.float64)
GRID_16_3D_MM = np.array(
    [[x, y, 0.0] for y in _GRID_COORDS_MM for x in _GRID_COORDS_MM],
    dtype=np.float64,
)
_GRID_COORDS_PAD = np.linspace(float(PAD_PX), float(PAD_PX + WARP_SIZE), 4, dtype=np.float64)
GRID_16_PAD_PX = np.array(
    [[x, y] for y in _GRID_COORDS_PAD for x in _GRID_COORDS_PAD],
    dtype=np.float32,
)


def _subpixel_peak_1d(profile, center_idx, half_win=14):
    """Find strongest local peak within [center_idx - half_win, center_idx + half_win] with parabolic sub-pixel fit."""
    n = len(profile)
    lo = max(1, int(center_idx - half_win))
    hi = min(n - 2, int(center_idx + half_win))
    if hi <= lo:
        return float(center_idx), 0.0
    sub = profile[lo:hi + 1]
    rel = int(np.argmax(sub))
    idx = lo + rel
    val = float(profile[idx])
    med_bg = float(np.median(sub)) + 1e-6
    snr = val / med_bg

    y_m, y_0, y_p = float(profile[idx - 1]), float(profile[idx]), float(profile[idx + 1])
    denom = y_m - 2.0 * y_0 + y_p
    delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-6 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    return float(idx) + delta, snr


def _fit_trimmed_line(xs, ys, is_vertical=True):
    """Fit a robust line (x = m*y + b if vertical, else y = m*x + b) with 2-pass residual trimming."""
    t = np.asarray(ys if is_vertical else xs, dtype=np.float64)
    v = np.asarray(xs if is_vertical else ys, dtype=np.float64)
    if len(t) < 4:
        return 0.0, float(np.median(v)) if len(v) else 0.0, 0

    med = float(np.median(v))
    keep = np.abs(v - med) <= 7.0
    if int(np.sum(keep)) < 4:
        keep = np.ones(len(v), dtype=bool)

    A = np.column_stack([t[keep], np.ones(int(np.sum(keep)))])
    m, b = np.linalg.lstsq(A, v[keep], rcond=None)[0]

    resid = np.abs(v - (m * t + b))
    inliers = resid <= 2.0
    if int(np.sum(inliers)) >= 4:
        A2 = np.column_stack([t[inliers], np.ones(int(np.sum(inliers)))])
        m, b = np.linalg.lstsq(A2, v[inliers], rcond=None)[0]
        if abs(m) > 0.14:
            m = float(np.clip(m, -0.14, 0.14))
            b = float(np.median(v[inliers] - m * t[inliers]))
        return float(m), float(b), int(np.sum(inliers))
    return 0.0, med, int(np.sum(keep))


def _intersect_hv(mv, bv, mh, bh):
    denom = 1.0 - mv * mh
    if abs(denom) < 1e-6:
        return float(bv), float(bh)
    y = (mh * bv + bh) / denom
    x = mv * y + bv
    return float(x), float(y)


def refine_cube_grid_16pt(frame, quad_2d, warped=None):
    """
    Sub-pixel 16-point 3x3 cube grid refinement in a 288x288 padded homography space.

    Key design:
      - Uses a UNIMODAL seam response: dark-valley response + horizontally/vertically
        Gaussian-merged RGB edge gradient (sigma=3px), which merges the two opposite
        edges of a black plastic bezel into a SINGLE sharp peak dead-center on the seam!
      - Fits the 4 internal seams (nominal x,y = 104, 184 in 288x288 padded coords),
        and directly refines the 4 outer borders (nominal 24, 264) anchored by the
        internal pitch so perspective foreshortening is preserved cleanly without
        amplifying noise!
    """
    quad = np.asarray(quad_2d, dtype=np.float32).reshape(4, 2)
    H_pad = cv2.getPerspectiveTransform(quad, DST_QUAD_PAD)
    H_pad_inv = cv2.getPerspectiveTransform(DST_QUAD_PAD, quad)

    padded = cv2.warpPerspective(frame, H_pad, (PAD_SIZE, PAD_SIZE), flags=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(padded, (3, 3), 0).astype(np.float32)
    gray = cv2.cvtColor(smooth.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Unimodal seam center detector:
    # 1. Dark valley peaks dead-center on black bezels (works on GAN / black-bordered cubes)
    # 2. Gaussian-merged RGB Sobel merges left/right sticker transitions into a single center peak (works on stickerless!)
    gx = np.max(np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)), axis=2)
    gy = np.max(np.abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)), axis=2)
    gx_merged = cv2.GaussianBlur(gx, (13, 3), 2.8)
    gy_merged = cv2.GaussianBlur(gy, (3, 13), 2.8)

    bg_x = cv2.blur(gray, (21, 3))
    bg_y = cv2.blur(gray, (3, 21))
    val_x = np.maximum(0.0, bg_x - gray)
    val_y = np.maximum(0.0, bg_y - gray)

    resp_v = 1.8 * val_x + 0.85 * gx_merged
    resp_h = 1.8 * val_y + 0.85 * gy_merged

    # Nominal internal seam positions in 288x288 padded space: 24 + 80 = 104, 24 + 160 = 184
    s1_nom = PAD_PX + 80
    s2_nom = PAD_PX + 160
    bands = [PAD_PX + b for b in (18, 32, 46, 60, 96, 112, 128, 144, 178, 194, 208, 222)]

    v1_pts, v2_pts = [], []
    h1_pts, h2_pts = [], []

    for b in bands:
        prof_v = np.mean(resp_v[b - 4:b + 5, :], axis=0)
        x1, snr1 = _subpixel_peak_1d(prof_v, s1_nom, half_win=16)
        x2, snr2 = _subpixel_peak_1d(prof_v, s2_nom, half_win=16)
        if snr1 >= 1.25:
            v1_pts.append((x1, float(b)))
        if snr2 >= 1.25:
            v2_pts.append((x2, float(b)))

        prof_h = np.mean(resp_h[:, b - 4:b + 5], axis=1)
        y1, snr3 = _subpixel_peak_1d(prof_h, s1_nom, half_win=16)
        y2, snr4 = _subpixel_peak_1d(prof_h, s2_nom, half_win=16)
        if snr3 >= 1.25:
            h1_pts.append((float(b), y1))
        if snr4 >= 1.25:
            h2_pts.append((float(b), y2))

    if min(len(v1_pts), len(v2_pts), len(h1_pts), len(h2_pts)) < 5:
        pts16_img = cv2.perspectiveTransform(GRID_16_PAD_PX.reshape(-1, 1, 2), H_pad_inv).reshape(16, 2)
        return {
            'ok': False,
            'pts16_img': pts16_img,
            'refined_quad': quad,
            'seam_inliers': 0,
            'mean_seam_shift_px': 0.0,
        }

    mv1, bv1, in1 = _fit_trimmed_line([p[0] for p in v1_pts], [p[1] for p in v1_pts], is_vertical=True)
    mv2, bv2, in2 = _fit_trimmed_line([p[0] for p in v2_pts], [p[1] for p in v2_pts], is_vertical=True)
    mh1, bh1, in3 = _fit_trimmed_line([p[0] for p in h1_pts], [p[1] for p in h1_pts], is_vertical=False)
    mh2, bh2, in4 = _fit_trimmed_line([p[0] for p in h2_pts], [p[1] for p in h2_pts], is_vertical=False)

    mid = PAD_SIZE * 0.5
    x1_mid = mv1 * mid + bv1
    x2_mid = mv2 * mid + bv2
    y1_mid = mh1 * mid + bh1
    y2_mid = mh2 * mid + bh2
    pitch_x = x2_mid - x1_mid
    pitch_y = y2_mid - y1_mid
    if not (66.0 <= pitch_x <= 94.0 and 66.0 <= pitch_y <= 94.0):
        pts16_img = cv2.perspectiveTransform(GRID_16_PAD_PX.reshape(-1, 1, 2), H_pad_inv).reshape(16, 2)
        return {
            'ok': False,
            'pts16_img': pts16_img,
            'refined_quad': quad,
            'seam_inliers': in1 + in2 + in3 + in4,
            'mean_seam_shift_px': 0.0,
        }

    # Directly refine the 4 outer cube-face borders (nominal x0=24, x3=264; y0=24, y3=264)
    # using the sharp outer sticker/bezel edge gradient within +-10px of expected pitch!
    # (Eliminates linear extrapolation noise amplification while staying anchored to the internal grid!)
    def _refine_outer_edge(edge_map, nom_m, nom_b, is_vert):
        pts = []
        for b in bands:
            expected = nom_m * b + nom_b
            if is_vert:
                prof = np.mean(edge_map[b - 4:b + 5, :], axis=0)
                pk, snr = _subpixel_peak_1d(prof, expected, half_win=11)
                if snr >= 1.35:
                    pts.append((pk, float(b)))
            else:
                prof = np.mean(edge_map[:, b - 4:b + 5], axis=1)
                pk, snr = _subpixel_peak_1d(prof, expected, half_win=11)
                if snr >= 1.35:
                    pts.append((float(b), pk))
        if len(pts) >= 5:
            m_e, b_e, _ = _fit_trimmed_line([p[0] for p in pts], [p[1] for p in pts], is_vertical=is_vert)
            # Blend 75% measured outer edge + 25% internal-grid extrapolation for stability
            return 0.75 * m_e + 0.25 * nom_m, 0.75 * b_e + 0.25 * nom_b
        return nom_m, nom_b

    # Outer edge response: sharp RGB boundary transition (works on dark OR light backgrounds)
    edge_v_outer = cv2.GaussianBlur(gx, (5, 3), 1.0) + 0.4 * val_x
    edge_h_outer = cv2.GaussianBlur(gy, (3, 5), 1.0) + 0.4 * val_y

    mv0, bv0 = _refine_outer_edge(edge_v_outer, 2.0 * mv1 - mv2, 2.0 * bv1 - bv2, True)
    mv3, bv3 = _refine_outer_edge(edge_v_outer, 2.0 * mv2 - mv1, 2.0 * bv2 - bv1, True)
    mh0, bh0 = _refine_outer_edge(edge_h_outer, 2.0 * mh1 - mh2, 2.0 * bh1 - bh2, False)
    mh3, bh3 = _refine_outer_edge(edge_h_outer, 2.0 * mh2 - mh1, 2.0 * bh2 - bh1, False)

    v_lines = [(mv0, bv0), (mv1, bv1), (mv2, bv2), (mv3, bv3)]
    h_lines = [(mh0, bh0), (mh1, bh1), (mh2, bh2), (mh3, bh3)]

    pts16_pad = np.zeros((16, 2), dtype=np.float32)
    for r in range(4):
        mh, bh = h_lines[r]
        for c in range(4):
            mv, bv = v_lines[c]
            px, py = _intersect_hv(mv, bv, mh, bh)
            pts16_pad[r * 4 + c] = [px, py]

    max_dev = float(np.max(np.linalg.norm(pts16_pad - GRID_16_PAD_PX, axis=1)))
    if max_dev > 26.0:
        pts16_img = cv2.perspectiveTransform(GRID_16_PAD_PX.reshape(-1, 1, 2), H_pad_inv).reshape(16, 2)
        return {
            'ok': False,
            'pts16_img': pts16_img,
            'refined_quad': quad,
            'seam_inliers': in1 + in2 + in3 + in4,
            'mean_seam_shift_px': 0.0,
        }

    pts16_img = cv2.perspectiveTransform(pts16_pad.reshape(-1, 1, 2), H_pad_inv).reshape(16, 2).astype(np.float32)
    refined_quad = pts16_img[[0, 3, 15, 12]].copy()
    mean_shift = float(np.mean([
        abs(x1_mid - s1_nom), abs(x2_mid - s2_nom),
        abs(y1_mid - s1_nom), abs(y2_mid - s2_nom),
    ]))

    return {
        'ok': True,
        'pts16_img': pts16_img,
        'refined_quad': refined_quad,
        'seam_inliers': int(in1 + in2 + in3 + in4),
        'mean_seam_shift_px': round(mean_shift, 2),
    }


def estimate_cube_pose_16pt(pts16_img, K, dist, prev_R=None):
    """
    Estimate 6DoF cube pose (R, t) from all 16 sub-pixel grid intersections:
      1. Solve both planar IPPE candidates on the refined outer 4 corners.
      2. Disambiguate planar mirror-flip ambiguity using temporal continuity (`prev_R`)
         when available, otherwise pick minimum 16-point reprojection error!
      3. Jointly refine (rvec, tvec) over all 16 3D-2D correspondences via Levenberg-Marquardt.
    """
    pts16 = np.asarray(pts16_img, dtype=np.float64).reshape(16, 2)
    outer4 = pts16[[0, 3, 15, 12]]
    outer3d = GRID_16_3D_MM[[0, 3, 15, 12]]

    candidates = []
    try:
        _n, rvecs, tvecs, _ = cv2.solvePnPGeneric(outer3d, outer4, K, dist, flags=cv2.SOLVEPNP_IPPE)
        for rv, tv in zip(rvecs, tvecs):
            if float(tv[2, 0]) <= 10.0:
                continue
            R_c, _ = cv2.Rodrigues(rv)
            front_n_cam = R_c @ np.array([0.0, 0.0, -1.0])
            if float(np.dot(front_n_cam, -tv.ravel())) <= 0:
                continue
            try:
                rv_ref, tv_ref = cv2.solvePnPRefineLM(GRID_16_3D_MM, pts16, K, dist, rv.copy(), tv.copy())
            except Exception:
                rv_ref, tv_ref = rv, tv
            R_ref, _ = cv2.Rodrigues(rv_ref)
            proj, _ = cv2.projectPoints(GRID_16_3D_MM, rv_ref, tv_ref, K, dist)
            re16 = float(np.mean(np.linalg.norm(proj.reshape(16, 2) - pts16, axis=1)))
            candidates.append((re16, R_ref, rv_ref, tv_ref))
    except Exception:
        pass

    if not candidates:
        init = estimate_cube_pose(outer4, K, dist)
        if not init.get('ok'):
            return {'ok': False}
        rv_ref, tv_ref = init['rvec'].copy(), init['tvec'].copy()
        try:
            rv_ref, tv_ref = cv2.solvePnPRefineLM(GRID_16_3D_MM, pts16, K, dist, rv_ref, tv_ref)
        except Exception:
            pass
        R_ref, _ = cv2.Rodrigues(rv_ref)
        proj, _ = cv2.projectPoints(GRID_16_3D_MM, rv_ref, tv_ref, K, dist)
        re16 = float(np.mean(np.linalg.norm(proj.reshape(16, 2) - pts16, axis=1)))
        candidates.append((re16, R_ref, rv_ref, tv_ref))

    # Temporal continuity disambiguation eliminates planar IPPE mirror-flip spikes!
    if prev_R is not None and len(candidates) >= 2:
        prev_R64 = np.asarray(prev_R, dtype=np.float64).reshape(3, 3)

        def _cand_score(item):
            re_px, R_c, _, _ = item
            dR = R_c.T @ prev_R64
            ang_deg = math.degrees(math.acos(float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
            return re_px + 0.15 * ang_deg

        candidates.sort(key=_cand_score)
    else:
        candidates.sort(key=lambda item: item[0])

    reproj_err, R, rvec, tvec = candidates[0]
    euler = _rot_matrix_to_euler_deg(R)
    dist_cm = float(np.linalg.norm(tvec)) / 10.0

    return {
        'ok': True,
        'rvec': rvec,
        'tvec': tvec,
        'R': R,
        'euler_deg': euler,
        'distance_cm': round(dist_cm, 1),
        'reproj_err_px': round(reproj_err, 2),
        'num_points': 16,
    }


def _rot_matrix_to_euler_deg(R):
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        yaw = math.degrees(math.atan2(-R[2, 0], sy))
        roll = 0.0
    return [round(pitch, 1), round(yaw, 1), round(roll, 1)]


class SE3PoseFilter:
    """
    Velocity-Filtered Lie-Group SE(3) Pose Filter (One-Euro lifted to SO(3) x R^3).

    Crucial One-Euro detail:
      Low-pass filters the SIGNED angular velocity vector `vel_w in so(3)` and linear
      velocity vector `vel_t in R^3` FIRST! Zero-mean frame-to-frame jitter cancels out
      (||vel_w|| ~ 0 -> low alpha -> 3x-5x jitter suppression), while sustained intentional
      hand rotation accumulates coherent velocity (||vel_w|| >> 40 deg/s -> high alpha -> low lag).
    """

    def __init__(self, rot_min_alpha=0.14, rot_max_alpha=0.88, trans_min_alpha=0.16, trans_max_alpha=0.88, vel_alpha=0.22, reset_gap_s=0.35):
        self.rot_min_alpha = rot_min_alpha
        self.rot_max_alpha = rot_max_alpha
        self.trans_min_alpha = trans_min_alpha
        self.trans_max_alpha = trans_max_alpha
        self.vel_alpha = vel_alpha
        self.reset_gap_s = reset_gap_s

        self._R = None
        self._t = None
        self._vel_w = np.zeros((3, 1), dtype=np.float64)
        self._vel_t = np.zeros((3, 1), dtype=np.float64)
        self._last_ts = None

    def reset(self):
        self._R = None
        self._t = None
        self._vel_w = np.zeros((3, 1), dtype=np.float64)
        self._vel_t = np.zeros((3, 1), dtype=np.float64)
        self._last_ts = None

    def update(self, pose_dict, timestamp=None):
        if not pose_dict or not pose_dict.get('ok'):
            return pose_dict

        now = time.perf_counter() if timestamp is None else float(timestamp)
        R_meas = np.asarray(pose_dict['R'], dtype=np.float64).reshape(3, 3)
        t_meas = np.asarray(pose_dict['tvec'], dtype=np.float64).reshape(3, 1)

        if self._R is None or self._last_ts is None or (now - self._last_ts) > self.reset_gap_s:
            self._R = R_meas.copy()
            self._t = t_meas.copy()
            self._vel_w[:] = 0.0
            self._vel_t[:] = 0.0
            self._last_ts = now
            out = dict(pose_dict)
            out['se3_filtered'] = True
            return out

        dt = max(1e-3, min(0.2, now - self._last_ts))
        self._last_ts = now

        delta_R = self._R.T @ R_meas
        delta_w, _ = cv2.Rodrigues(delta_R)
        ang_rad = float(np.linalg.norm(delta_w))

        if ang_rad > math.radians(50.0):
            self._R = R_meas.copy()
            self._t = t_meas.copy()
            self._vel_w[:] = 0.0
            self._vel_t[:] = 0.0
        else:
            # Low-pass filter SIGNED velocity vector first (cancels zero-mean PnP noise!)
            inst_w = delta_w / dt
            self._vel_w = (1.0 - self.vel_alpha) * self._vel_w + self.vel_alpha * inst_w
            filt_ang_speed_dps = math.degrees(float(np.linalg.norm(self._vel_w)))

            u_r = float(np.clip((filt_ang_speed_dps - 25.0) / 115.0, 0.0, 1.0))
            alpha_r = self.rot_min_alpha + (self.rot_max_alpha - self.rot_min_alpha) * u_r
            step_R, _ = cv2.Rodrigues(delta_w * alpha_r)
            self._R = self._R @ step_R
            U, _, Vt = np.linalg.svd(self._R)
            self._R = U @ Vt
            if np.linalg.det(self._R) < 0:
                U[:, -1] *= -1
                self._R = U @ Vt

            inst_v = (t_meas - self._t) / dt
            self._vel_t = (1.0 - self.vel_alpha) * self._vel_t + self.vel_alpha * inst_v
            filt_lin_speed = float(np.linalg.norm(self._vel_t))

            u_t = float(np.clip((filt_lin_speed - 35.0) / 220.0, 0.0, 1.0))
            alpha_t = self.trans_min_alpha + (self.trans_max_alpha - self.trans_min_alpha) * u_t
            self._t = (1.0 - alpha_t) * self._t + alpha_t * t_meas

        rvec_f, _ = cv2.Rodrigues(self._R)
        out = dict(pose_dict)
        out['raw_euler_deg'] = pose_dict['euler_deg']
        out['R'] = self._R.copy()
        out['rvec'] = rvec_f
        out['tvec'] = self._t.copy()
        out['euler_deg'] = _rot_matrix_to_euler_deg(self._R)
        out['distance_cm'] = round(float(np.linalg.norm(self._t)) / 10.0, 1)
        out['se3_filtered'] = True
        return out
