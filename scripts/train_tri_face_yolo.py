#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train & evaluate 7-Keypoint 3-Face YOLOv8n-pose model (models/cube_triface_best.pt)
and benchmark 7-point non-coplanar 6DoF solvePnP accuracy.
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


def evaluate_val(model, data_dir):
    img_paths = sorted(glob.glob(os.path.join(data_dir, 'images', 'val', '*.jpg')))
    errors = []
    tp, pos, fp, neg = 0, 0, 0, 0
    ms_list = []

    for p in img_paths:
        lp = p.replace('/images/', '/labels/').replace('.jpg', '.txt')
        txt = open(lp).read().strip()
        im = cv2.imread(p)
        h, w = im.shape[:2]

        t0 = time.perf_counter()
        res = model.predict(im, imgsz=640, conf=0.35, verbose=False)[0]
        ms_list.append((time.perf_counter() - t0) * 1000.0)

        has_pred = res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None
        if not txt:
            neg += 1
            if has_pred:
                fp += 1
            continue

        pos += 1
        if not has_pred:
            continue

        tp += 1
        parts = list(map(float, txt.split()))
        gt_kps = np.array([[parts[5 + k * 3] * w, parts[5 + k * 3 + 1] * h] for k in range(7)], dtype=np.float32)
        best_i = int(res.boxes.conf.argmax().item())
        pred_kps = res.keypoints.xy[best_i].cpu().numpy()[:7]
        errors.extend(np.linalg.norm(pred_kps - gt_kps, axis=1).tolist())

    mean_ms = float(np.mean(ms_list[5:])) if len(ms_list) > 5 else float(np.mean(ms_list))
    return {
        'recall': tp / max(1, pos),
        'tp': tp,
        'pos': pos,
        'fp': fp,
        'neg': neg,
        'mean_kp_err_px': float(np.mean(errors)) if errors else -1.0,
        'median_kp_err_px': float(np.median(errors)) if errors else -1.0,
        'p95_kp_err_px': float(np.percentile(errors, 95)) if errors else -1.0,
        'latency_ms': mean_ms,
        'fps': 1000.0 / max(0.1, mean_ms),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=os.path.join(ROOT_DIR, 'datasets/cube_triface/data.yaml'))
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f'Training 7-Keypoint Tri-Face YOLOv8n-pose on device={device}')

    model = YOLO('yolov8n-pose.pt')
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=4,
        project=os.path.join(ROOT_DIR, 'runs/cube_triface'),
        name='yolov8n_7kp',
        exist_ok=True,
        degrees=12.0,
        translate=0.1,
        scale=0.35,
        perspective=0.0004,
        fliplr=0.5,
        mosaic=0.8,
        patience=10,
        verbose=True,
    )

    best_src = os.path.join(ROOT_DIR, 'runs/cube_triface/yolov8n_7kp/weights/best.pt')
    os.makedirs(os.path.join(ROOT_DIR, 'models'), exist_ok=True)
    best_dst = os.path.join(ROOT_DIR, 'models/cube_triface_best.pt')
    shutil.copy2(best_src, best_dst)
    print(f'Saved 7-kp tri-face weights to {best_dst}')

    best = YOLO(best_dst)
    metrics = best.val(data=args.data, imgsz=args.imgsz, device=device, verbose=False)
    print('=== 7-KP TRI-FACE VALIDATION METRICS ===')
    print(f'  Box  mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}')
    print(f'  Pose mAP50: {metrics.pose.map50:.4f} | mAP50-95: {metrics.pose.map:.4f}')

    stats = evaluate_val(best, os.path.dirname(args.data))
    print('=== 7-KP PIXEL ERROR & SPEED ===')
    for k, v in stats.items():
        print(f'  {k}: {v:.3f}' if isinstance(v, float) else f'  {k}: {v}')


if __name__ == '__main__':
    main()
