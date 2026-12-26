#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train & evaluate YOLOv8n-pose 4-corner Rubik's Cube detector on local GPU.
Exports best weights to models/cube_pose_best.pt and runs both validation
benchmarks and zero-shot real-world GAN cube evaluation.
"""

import argparse
import glob
import os
import shutil
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def evaluate_val_pixel_error(model, data_dir):
    img_paths = sorted(glob.glob(os.path.join(data_dir, 'images', 'val', '*.jpg')))
    errors = []
    detected_pos = 0
    total_pos = 0
    fp_neg = 0
    total_neg = 0
    latencies_ms = []

    for p in img_paths:
        lp = p.replace('/images/', '/labels/').replace('.jpg', '.txt')
        txt = open(lp).read().strip()
        im = cv2.imread(p)
        h, w = im.shape[:2]

        t0 = time.perf_counter()
        res = model.predict(im, imgsz=640, conf=0.35, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        has_pred = res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None
        if not txt:
            total_neg += 1
            if has_pred:
                fp_neg += 1
            continue

        total_pos += 1
        if not has_pred:
            continue

        detected_pos += 1
        parts = list(map(float, txt.split()))
        gt_kps = np.array([[parts[5 + k * 3] * w, parts[5 + k * 3 + 1] * h] for k in range(4)], dtype=np.float32)

        # Take highest-confidence detection
        best_i = int(res.boxes.conf.argmax().item())
        pred_kps = res.keypoints.xy[best_i].cpu().numpy()[:4]
        dists = np.linalg.norm(pred_kps - gt_kps, axis=1)
        errors.extend(dists.tolist())

    mean_err = float(np.mean(errors)) if errors else -1.0
    med_err = float(np.median(errors)) if errors else -1.0
    p95_err = float(np.percentile(errors, 95)) if errors else -1.0
    mean_ms = float(np.mean(latencies_ms[5:])) if len(latencies_ms) > 5 else float(np.mean(latencies_ms))
    return {
        'recall': detected_pos / max(1, total_pos),
        'detected_pos': detected_pos,
        'total_pos': total_pos,
        'fp_neg': fp_neg,
        'total_neg': total_neg,
        'mean_kp_err_px': mean_err,
        'median_kp_err_px': med_err,
        'p95_kp_err_px': p95_err,
        'mean_latency_ms': mean_ms,
        'fps': 1000.0 / max(0.1, mean_ms),
    }


def evaluate_real_images(model, out_dir):
    from colordetection import color_detector
    from cv_engine import CameraScanner, DST_QUAD, WARP_SIZE

    os.makedirs(out_dir, exist_ok=True)
    scanner = CameraScanner()

    test_cases = [
        (
            'real_gan_white',
            '/home/svania/.gemini/antigravity/brain/2e9540e0-343b-4252-835f-d3bc6f8f090e/.user_uploaded/media_1798260016287_2ca4ec0b.jpg',
            True,  # crop webcam window area
        ),
        (
            'demo_solve_mode',
            os.path.join(ROOT_DIR, 'demo-solve-mode.jpg'),
            False,
        ),
    ]

    kp_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    kp_names = ['TL', 'TR', 'BR', 'BL']

    for tag, path, need_crop in test_cases:
        if not os.path.exists(path):
            continue
        im = cv2.imread(path)
        if need_crop:
            h, w = im.shape[:2]
            im = cv2.resize(im[int(h * 0.17):int(h * 0.83), int(w * 0.06):int(w * 0.80)], (640, 480))

        t0 = time.perf_counter()
        res = model.predict(im, imgsz=640, conf=0.25, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0

        vis = im.copy()
        if res.boxes is not None and len(res.boxes) > 0:
            best_i = int(res.boxes.conf.argmax().item())
            conf = float(res.boxes.conf[best_i].item())
            x1, y1, x2, y2 = [int(v) for v in res.boxes.xyxy[best_i].cpu().numpy()]
            kps = res.keypoints.xy[best_i].cpu().numpy()[:4].astype(np.float32)

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 2)
            cv2.polylines(vis, [kps.astype(np.int32).reshape((-1, 1, 2))], True, (60, 255, 80), 2, cv2.LINE_AA)
            for k in range(4):
                px, py = int(kps[k, 0]), int(kps[k, 1])
                cv2.circle(vis, (px, py), 6, kp_colors[k], -1, cv2.LINE_AA)
                cv2.putText(vis, kp_names[k], (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(vis, f'YOLO-pose conf={conf:.2f} ({ms:.1f}ms)', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 120), 2)

            # Homography warp from YOLO 4 corners -> 240x240 -> 9 sticker colors
            H = cv2.getPerspectiveTransform(kps, DST_QUAD)
            warped = cv2.warpPerspective(im, H, (WARP_SIZE, WARP_SIZE))
            colors = [
                color_detector.get_closest_color(scanner._extract_warped_cell_bgr(warped, idx, False))['color_name']
                for idx in range(9)
            ]
            cv2.imwrite(os.path.join(out_dir, f'{tag}_warped.jpg'), warped)
            print(f'[REAL TEST: {tag}] DETECTED! conf={conf:.3f}, latency={ms:.1f}ms, colors={colors}')
        else:
            print(f'[REAL TEST: {tag}] NOT DETECTED (latency={ms:.1f}ms)')

        cv2.imwrite(os.path.join(out_dir, f'{tag}_pred.jpg'), vis)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=os.path.join(ROOT_DIR, 'datasets/cube_pose/data.yaml'))
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f'Training YOLOv8n-pose on device={device} ({torch.cuda.get_device_name(0) if device == 0 else "CPU"})')

    model = YOLO('yolov8n-pose.pt')
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=4,
        project=os.path.join(ROOT_DIR, 'runs/cube_pose'),
        name='yolov8n_4kp',
        exist_ok=True,
        degrees=10.0,
        translate=0.1,
        scale=0.35,
        perspective=0.0004,
        fliplr=0.5,
        mosaic=0.8,
        patience=10,
        verbose=True,
    )

    best_src = os.path.join(ROOT_DIR, 'runs/cube_pose/yolov8n_4kp/weights/best.pt')
    models_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    best_dst = os.path.join(models_dir, 'cube_pose_best.pt')
    shutil.copy2(best_src, best_dst)
    print(f'Saved best model weights to: {best_dst}')

    best_model = YOLO(best_dst)
    metrics = best_model.val(data=args.data, imgsz=args.imgsz, device=device, verbose=False)
    print('=== VALIDATION METRICS ===')
    print(f'  Box  mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}')
    print(f'  Pose mAP50: {metrics.pose.map50:.4f} | mAP50-95: {metrics.pose.map:.4f}')

    px_stats = evaluate_val_pixel_error(best_model, os.path.dirname(args.data))
    print('=== VAL CORNER PIXEL ERROR & SPEED ===')
    for k, v in px_stats.items():
        print(f'  {k}: {v:.3f}' if isinstance(v, float) else f'  {k}: {v}')

    print('=== ZERO-SHOT REAL-WORLD EVALUATION ===')
    evaluate_real_images(best_model, os.path.join(ROOT_DIR, 'runs/cube_pose/real_eval'))


if __name__ == '__main__':
    main()
