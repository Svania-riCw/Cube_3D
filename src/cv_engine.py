#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless OpenCV webcam scanner, contour detector (including logo centers), and color calibration."""

import threading
import time
import cv2
import numpy as np

from colordetection import color_detector
from config import config
from constants import CUBE_PALETTE, STICKER_CONTOUR_COLOR

CALIBRATION_ORDER = ['green', 'red', 'blue', 'orange', 'white', 'yellow']

COLOR_BGR_DISPLAY = {
    'red':    (40, 40, 235),
    'orange': (25, 140, 255),
    'blue':   (235, 95, 30),
    'green':  (55, 200, 60),
    'white':  (245, 245, 245),
    'yellow': (20, 225, 250),
}


class CameraScanner:
    """Thread-safe OpenCV webcam scanner for the web application."""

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
        self._latest_frame = None
        self._latest_contours = []

        self._average_sticker_colors = {}
        self.preview_colors = ['white'] * 9

        # Calibration workflow state
        self.calibrate_mode = False
        self.calibrate_index = 0
        self.calibrated_colors = {}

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
        return cam

    def _find_contours(self, dilated_frame):
        """Find 9 sticker contours (with 8-outer-sticker fallback for logo/circular center caps)."""
        contours, _ = cv2.findContours(dilated_frame, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        final_contours = []

        # Step 1: Filter square-ish contours
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.1 * perimeter, True)
            if len(approx) == 4:
                area = cv2.contourArea(contour)
                (x, y, w, h) = cv2.boundingRect(approx)
                ratio = w / float(h) if h else 0
                if 0.8 <= ratio <= 1.2 and 28 <= w <= 70 and area / (w * h) > 0.4:
                    final_contours.append((x, y, w, h))

        if len(final_contours) < 8:
            return [], False

        # Step 2 & 3: Standard 9-neighbor detection around center sticker
        found = False
        reconstructed = False
        matched_group = []

        for contour in final_contours:
            (x, y, w, h) = contour
            center_x = x + w / 2.0
            center_y = y + h / 2.0
            radius = 1.5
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

        # Step 3b: Fallback for faces with logo/circular center (e.g. GAN white center)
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
                    if not (2.2 * avg_h <= dy <= 3.8 * avg_h and abs(dx) <= 1.2 * avg_w):
                        continue
                    if not (0.7 <= w1 / float(w2) <= 1.3 and 0.7 <= h1 / float(h2) <= 1.3):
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

    def _extract_sticker_bgr(self, frame, contour, index, reconstructed_center):
        """Extract glare-resistant BGR color for a sticker (handling logo centers cleanly)."""
        (x, y, w, h) = contour
        fh, fw = frame.shape[:2]

        if index == 4 and reconstructed_center:
            y1, y2 = max(0, y), min(fh, y + h)
            x1, x2 = max(0, x), min(fw, x + w)
            roi = frame[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
            if rh > 4 and rw > 4:
                yy, xx = np.ogrid[:rh, :rw]
                r = min(rw, rh) / 2.0
                dist = np.sqrt((xx - rw / 2.0) ** 2 + (yy - rh / 2.0) ** 2)
                circle_pixels = np.float32(roi[dist <= 0.85 * r])
                if len(circle_pixels) > 0:
                    luma = circle_pixels.mean(axis=1)
                    bright = circle_pixels[luma >= np.percentile(luma, 60)]
                    if len(bright) > 0:
                        return tuple(float(v) for v in bright.mean(axis=0))

        # Inner ROI trimmed away from black sticker borders
        pad_y = max(4, int(h * 0.2))
        pad_x = max(4, int(w * 0.25))
        y1, y2 = max(0, y + pad_y), min(fh, y + h - pad_y)
        x1, x2 = max(0, x + pad_x), min(fw, x + w - pad_x)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return (255.0, 255.0, 255.0)

        pixels = np.float32(roi.reshape(-1, 3))
        if len(pixels) >= 16:
            # Trim top 15% (specular glare) and bottom 10% (shadows/dust)
            luma = pixels.mean(axis=1)
            lo = np.percentile(luma, 10)
            hi = np.percentile(luma, 85)
            mid = pixels[(luma >= lo) & (luma <= hi)]
            if len(mid) > 0:
                return tuple(float(v) for v in mid.mean(axis=0))

        return tuple(float(v) for v in pixels.mean(axis=0))

    def _update_preview(self, frame, contours, reconstructed_center):
        max_rounds = 6
        updated_names = list(self.preview_colors)

        for idx, contour in enumerate(contours):
            avg_bgr = self._extract_sticker_bgr(frame, contour, idx, reconstructed_center)
            color_name = color_detector.get_closest_color(avg_bgr)['color_name']

            hist = self._average_sticker_colors.setdefault(idx, [])
            hist.append(color_name)
            if len(hist) > max_rounds:
                hist.pop(0)

            # Mode over sliding window for rock-solid stability
            counts = {}
            for c in hist:
                counts[c] = counts.get(c, 0) + 1
            updated_names[idx] = max(counts, key=counts.get)

        self.preview_colors = updated_names

    def _draw_overlay(self, frame, contours, reconstructed_center):
        vis = frame.copy()
        if len(contours) == 9:
            if self.calibrate_mode:
                (x, y, w, h) = contours[4]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 220, 40), 3)
            else:
                for idx, (x, y, w, h) in enumerate(contours):
                    box_color = (255, 210, 40) if (idx == 4 and reconstructed_center) else STICKER_CONTOUR_COLOR
                    cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, 2)
                    # Draw small color badge in top-left of each detected sticker
                    cname = self.preview_colors[idx]
                    badge_bgr = COLOR_BGR_DISPLAY.get(cname, (180, 180, 180))
                    cv2.rectangle(vis, (x + 3, y + 3), (x + 15, y + 15), (20, 20, 20), -1)
                    cv2.rectangle(vis, (x + 4, y + 4), (x + 14, y + 14), badge_bgr, -1)
        else:
            # Subtle centering guide box when cube not yet locked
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
            ok, frame = cam.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.blur(gray, (3, 3))
            canny = cv2.Canny(blurred, 30, 60, 3)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            dilated = cv2.dilate(canny, kernel)

            contours, reconstructed = self._find_contours(dilated)

            with self._lock:
                self._latest_frame = frame
                self._latest_contours = contours
                self.reconstructed_center = reconstructed
                if len(contours) == 9:
                    self.detected = True
                    if not self.calibrate_mode:
                        self._update_preview(frame, contours, reconstructed)
                else:
                    self.detected = False

                vis = self._draw_overlay(frame, contours, reconstructed)
                ok_jpg, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    self._latest_jpeg = buf.tobytes()

            time.sleep(0.025)

        cam.release()
        with self._lock:
            self._cam = None
            self.camera_ok = False

    def get_jpeg_frame(self):
        with self._lock:
            return self._latest_jpeg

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
            }

    def capture_face(self):
        with self._lock:
            if not self.detected:
                return {'ok': False, 'error': '当前画面未锁定到魔方 9 宫格，请将魔方正对摄像头并保持稳定。'}
            stickers = list(self.preview_colors)
            center_color = stickers[4]
            return {
                'ok': True,
                'center_color': center_color,
                'stickers': stickers,
                'reconstructed_center': self.reconstructed_center,
            }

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
            if not self.detected or len(self._latest_contours) != 9 or self._latest_frame is None:
                return {'ok': False, 'error': '未检测到魔方，请将对应颜色的中心块对准镜头后再采样'}
            if self.calibrate_index >= len(CALIBRATION_ORDER):
                return {'ok': False, 'error': '已完成全部 6 色校准'}

            target_color = CALIBRATION_ORDER[self.calibrate_index]
            avg_bgr = self._extract_sticker_bgr(
                self._latest_frame,
                self._latest_contours[4],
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
                    import json
                    json.dump(config.settings, f)
            self._average_sticker_colors.clear()
        return self.get_status()
