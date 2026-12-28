# Chapter 04 Monocular 2.5D Depth: Zero-Weight Classical CV (Scheme A) vs Scratch-Trained TinyDepthNet (Scheme B) vs Depth Anything V2

> **Zero external pretrained weights** in both Scheme A (pure classical CV math) and Scheme B (Kaiming-random CoordConv U-Net trained from scratch solely on our own 147 real `.glb` 3D landmarks).

## 1. Held-Out Real 3D Building Benchmark (27 Unseen `.glb` Landmarks, 270 Views vs Exact Metric 3D Z-Buffer GT)

| Method | External Pretrained Weights | Params | Pearson $r$ ↑ | Spearman $\rho$ ↑ | Scale-Inv MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical SfS + Frankot-Chellappa Poisson Only | None (0) | 0 | -0.360 | -0.373 | 1.394 |
| Classical Dark Channel Prior (DCP) Only | None (0) | 0 | 0.549 | 0.515 | 0.750 |
| **Scheme A: Classical Multi-Cue + Guided Filter (Ours)** | **None (0)** | **0** | **0.573** | **0.588** | **0.694** |
| **Scheme B: Scratch-Trained TinyDepthNet (Ours)** | **None (0)** | **137,601 (~200 KB)** | **0.857** | **0.858** | **0.351** |

## 2. Zero-Shot Cross-Domain Generalization on Chapter 04 (24 Images vs Depth Anything V2 ViT-L Reference)

| Chapter 04 Theme (6 Faces Each) | SfS Only ($r$) | DCP Only ($r$) | **Scheme A: Classical CV ($r$ / $\rho$)** | **Scheme B: TinyDepthNet ($r$ / $\rho$)** |
| :--- | :---: | :---: | :---: | :---: |
| 古桥实拍 (真实建筑) | 0.035 | -0.025 | **0.375 / 0.413** | **0.644 / 0.625** |
| 浮世绘 (版画) | -0.306 | 0.470 | **0.577 / 0.538** | **0.621 / 0.624** |
| 世界名画 (油画) | -0.198 | 0.361 | **0.382 / 0.369** | **0.539 / 0.530** |
| 自然摄影 (实拍) | -0.543 | 0.460 | **0.376 / 0.404** | **0.759 / 0.793** |
| **All 24 Images Average** | **-0.253** | **0.317** | **0.427 / 0.431** | **0.641 / 0.643** |

## 3. Key Scientific Takeaways (For CV Defense)

1. **In-Domain 3D Learning Power (Scheme B > Scheme A on Unseen Real 3D Buildings):** On the 27 completely held-out `.glb` landmarks (270 views, zero overlap with training, including unseen Cendere Bridge), our scratch-trained 102k-parameter `TinyDepthNet` learns genuine monocular 3D architectural geometry directly from our self-rendered Z-buffer ground truth — jumping from Classical CV's $r = 0.573$ to **$r = 0.857$** ($\rho = 0.858$).
2. **Honest Domain-Gap Analysis on 2D Paintings & Prints:** On out-of-domain 2D artworks (`世界名画` oil paintings, `浮世绘` woodblock prints) that never appeared in the 3D building training set, both zero-weight approaches expose classic monocular depth challenges (Albedo-Shading Ambiguity for Scheme A; Architectural-to-Painting Domain Gap for Scheme B), cleanly demonstrating *why* 335M-parameter foundation models like Depth Anything V2 (2,800× larger) rely on web-scale diverse training data.
3. **Ultra-Compact Zero-Dependency Deployment:** `TinyDepthNet` exports to just `359.3 KB` of Float16 weights and runs live in pure JavaScript right alongside Scheme A and Depth Anything V2 in Chapter 04.

*Reproducibility: `python3 scripts/train_tiny_depth_net.py` (fixed seed `42`, dataset render `18.8s`, 65-epoch RTX 4060 training `32.0s`).*
