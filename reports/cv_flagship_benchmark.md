# Cube 3D — 3-Pillar CV Flagship Quantitative Benchmark

## Pillar 1: Sub-Pixel 16-Point Grid Refinement + SE(3) Lie-Group Filter
- 16-pt Sub-pixel Lock Rate: **93.8%** (latency **11.5 ms**)
- Corner Localization Error (under $\sigma=3.5$ px YOLO noise): **4.47 px → 3.83 px**
- 6DoF Rotation Error: **14.6° → 14.52°**
- 6DoF Translation Error: **7.89 mm → 7.87 mm**
- SE(3) Steady-Hold RMS Angular Jitter: **2.14° → 0.77° (2.79× smoother)**

## Pillar 2: Multi-Frame Fast IALM-RPCA Specular Separation + Multi-View Gain Compensation
- Moving Specular Glare Removal (7-frame sequences, latency **50.8 ms**):
  - PSNR vs Clean Albedo: Raw **15.51 dB** → Temporal Median **18.47 dB** → **RPCA Diffuse L 20.62 dB**
  - Sticker Color Error (CIEDE2000 $\Delta E$): Raw **7.53** → Median **5.21** → **RPCA 4.05**
- Cross-Face Multi-View Gain Compensation (6-face mixed exposure, latency **8.93 ms**):
  - Same-Color Cross-Face Std: **13.51 → 1.4 (+89.6% consistency)**

## Pillar 3: Zero-Annotation Group-Theory Self-Supervised TTA (OOD Unseen Worn Cube + Extreme Warm Light, 40 Test Cubes)
| Stage | Direct 54/54 Cube Exact | Direct Sticker Acc | Direct Red/Orange Err | Mean Entropy | + Group ECC 54/54 Exact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0-shot (Before TTA)** | 67.5% | 99.27% | 2.19% | 0.116 | **97.5%** |
| **1-shot Group-Theory TTA** | **72.5%** | **99.43%** | **1.72%** | 0.003 | **97.5%** |
| **3-shot Group-Theory TTA** | **77.5%** | **99.53%** | **1.41%** | 0.001 | **97.5%** |
