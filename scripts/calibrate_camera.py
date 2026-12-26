#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zhang's Chessboard Camera Calibration Utility (cv2.calibrateCamera).
Captures chessboard views from webcam and saves camera matrix K & distortion
coefficients to ~/.config/qbr/camera_calib.json for accurate 6DoF solvePnP.
"""

import argparse
import json
import os
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Calibrate webcam intrinsics with a chessboard')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--cols', type=int, default=9, help='Inner corners per row (default 9)')
    parser.add_argument('--rows', type=int, default=6, help='Inner corners per col (default 6)')
    parser.add_argument('--square-mm', type=float, default=25.0, help='Square size in mm')
    parser.add_argument('--samples', type=int, default=15, help='Number of snapshots to collect')
    args = parser.parse_args()

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm

    objpoints = []
    imgpoints = []

    cam = cv2.VideoCapture(args.camera)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f'Show a {args.cols}x{args.rows} chessboard. Press SPACE to capture ({args.samples} needed), ESC to finish.')
    gray_shape = None

    while len(objpoints) < args.samples:
        ok, frame = cam.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_shape = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        vis = frame.copy()
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vis, pattern, corners2, found)

        cv2.putText(
            vis,
            f'Captured {len(objpoints)}/{args.samples} | SPACE=capture ESC=quit',
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 240, 120), 2
        )
        cv2.imshow('Camera Calibration (Zhang)', vis)
        key = cv2.waitKey(15) & 0xFF
        if key == 27:
            break
        if key == 32 and found:
            objpoints.append(objp)
            imgpoints.append(corners2)
            print(f'Captured sample {len(objpoints)}/{args.samples}')

    cam.release()
    cv2.destroyAllWindows()

    if len(objpoints) < 5:
        print('Not enough chessboard captures (need at least 5).')
        return

    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray_shape, None, None)
    out_path = os.path.expanduser('~/.config/qbr/camera_calib.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'rms_reproj_error_px': float(rms),
            'image_size': list(gray_shape),
            'camera_matrix': K.tolist(),
            'dist_coeffs': dist.tolist(),
        }, f, indent=2)
    print(f'Calibration saved to {out_path} (RMS reprojection error = {rms:.4f} px)')


if __name__ == '__main__':
    main()
