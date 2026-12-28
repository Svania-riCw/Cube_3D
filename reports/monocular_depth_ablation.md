# Chapter 04 Monocular 2.5D Depth: Zero-Weight Classical CV (Scheme A) vs Multi-Domain Scratch TinyDepthNet-v2 (Scheme B)

> **Zero external pretrained weights** in both Scheme A (0 params) and Scheme B (`TinyDepthNet-v2`, `304,161` BN-folded params = `793 KB` Float16, Kaiming random init, trained strictly from scratch on `3,288` real 3D + real-sensor RGB-D pairs: 120 `.glb` landmarks + DIODE FARO LiDAR + NYU Depth v2 Kinect).

## 1. Held-Out Real 3D Building Benchmark (27 Unseen `.glb` Landmarks, 270 Views vs Metric 3D Z-Buffer GT)

| Method | External Pretrained Weights | Params | Pearson $r$ ↑ | Spearman $\rho$ ↑ | Scale-Inv MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical SfS + Frankot-Chellappa Poisson Only | None (0) | 0 | -0.151 | -0.150 | 1.249 |
| Classical Dark Channel Prior (DCP) Only | None (0) | 0 | 0.498 | 0.469 | 0.778 |
| **Scheme A: Classical Multi-Cue + Guided Filter (Ours)** | **None (0)** | **0** | **0.624** | **0.625** | **0.657** |
| **Scheme B v2: Scratch TinyDepthNet-v2 (Ours)** | **None (0)** | **304,161 (793 KB)** | **0.882** | **0.874** | **0.322** |

## 2. Held-Out Real-Sensor RGB-D Benchmarks (Unseen DIODE LiDAR & NYU Kinect Scenes)

| Real-Sensor Held-Out Test Split | Views | Scheme A Classical CV ($r$ / $\rho$) | **Scheme B v2 TinyDepthNet-v2 ($r$ / $\rho$ / SI-MAE)** |
| :--- | :---: | :---: | :---: |
| DIODE Outdoor+Indoor LiDAR | 25 | 0.321 / 0.335 | **0.576 / 0.562 / 0.677** |
| NYU Depth v2 Indoor Kinect | 77 | 0.274 / 0.272 | **0.907 / 0.906 / 0.248** |

## 3. Zero-Shot Cross-Domain Generalization on Chapter 04 (24 Images vs Depth Anything V2 ViT-L Reference)

| Chapter 04 Theme (6 Faces Each) | SfS Only ($r$) | DCP Only ($r$) | **Scheme A: Classical CV ($r$ / $\rho$)** | **Scheme B v2: TinyDepthNet-v2 ($r$ / $\rho$)** |
| :--- | :---: | :---: | :---: | :---: |
| 古桥实拍 (真实建筑) | 0.043 | -0.030 | **0.365 / 0.400** | **0.608 / 0.578** |
| 浮世绘 (版画) | -0.249 | 0.473 | **0.597 / 0.581** | **0.667 / 0.661** |
| 世界名画 (油画) | -0.164 | 0.355 | **0.405 / 0.396** | **0.497 / 0.482** |
| 自然摄影 (实拍) | -0.486 | 0.480 | **0.466 / 0.478** | **0.735 / 0.749** |
| **All 24 Images Average** | **-0.214** | **0.320** | **0.458 / 0.464** | **0.627 / 0.617** |

*Reproducibility: `python3 scripts/fetch_rgbd_subset.py && python3 scripts/train_tiny_depth_net.py` (fixed seed `42`, 3D render `10.6s`, 120-epoch RTX 4060 training `294.3s`).*
