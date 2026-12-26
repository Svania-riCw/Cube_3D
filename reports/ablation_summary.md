# Cube 3D — CV Ablation & Quantitative Benchmark Summary

## 1. Cube Detection & 4-Corner Localization (300 Val Images: 269 Pos + 31 Hard Neg)

| Detector | Recall (%) | FP Rate (%) | Mean Corner Err (px) | Latency (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenCV Canny + 3×3 Contours | 61.34% | 9.68% | 30.41 | 1.11 | 899.9 |
| **YOLOv8n-pose (RTX 4060)** | **100.0%** | **0.0%** | **5.91** | **6.7** | **149.2** |

## 2. Color Classification Ablation (80 Scrambled Cubes × 3 Lighting Domains)

| Lighting Domain | Method | Sticker Acc (%) | Whole-Cube 54/54 Exact (%) | Red/Orange Error (%) |
| :--- | :--- | :---: | :---: | :---: |
| Neutral | Greedy RGB | 99.95% | 97.5% | 0.16% |
| Neutral | Greedy CIE Lab (CIEDE2000) | 100.0% | 100.0% | 0.0% |
| Neutral | **WB + 6×9 Hungarian** | 100.0% | 100.0% | 0.0% |
| Warm Tungsten | Greedy RGB | 96.51% | 15.0% | 10.47% |
| Warm Tungsten | Greedy CIE Lab (CIEDE2000) | 96.54% | 15.0% | 9.53% |
| Warm Tungsten | **WB + 6×9 Hungarian** | 96.35% | 27.5% | 10.94% |
| Cool + Glare | Greedy RGB | 97.63% | 35.0% | 7.11% |
| Cool + Glare | Greedy CIE Lab (CIEDE2000) | 97.86% | 41.25% | 6.33% |
| Cool + Glare | **WB + 6×9 Hungarian** | 98.44% | 67.5% | 4.69% |

## 3. 3D Geometry Benchmarks

- **$4^6$ Orientation Alignment CSP + Group Theory** (100 randomly rotated scrambled cubes): Exact Recovery = **100.0%**, Unique Solution = **100.0%**, Avg Visited Nodes = **88.1 / 4096** (**46.5×** pruning speedup), Avg Time = **16.37 ms**.
- **6DoF `solvePnP` (IPPE_SQUARE)** (150 3D poses, corner noise $\sigma = 2.0$ px): Mean Rotation Error = **6.51°** (median **4.37°**), Mean Translation Error = **5.22 mm**, Mean Reprojection Error = **1.16 px**.
