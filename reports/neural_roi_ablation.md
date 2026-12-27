# ConvNeXt-Tiny 3×3 RoIAlign Dual-Head vs Original CIE Lab Pipeline — Simulation Comparison

- **Model**: `ConvNeXt-Tiny` (Stage3 14×14 + Stage4 7×7 + Global Context + 3×3 Inset `RoIAlign`) — `13.35 ms/face` (75 FPS), `35.78 ms / 6-face batch`

- **Test Scale**: `50` scrambled 54-sticker cubes per domain (`250` cubes = `1500` faces)


## 1. Whole-Cube 54/54 Exact Match (%) & Red/Orange Error (%)

| Lighting Domain | Lab Greedy | Lab + 6×9 Hungarian | Lab Joint MAP (4⁶+ECC) | **RoI-Net Direct** | **RoI-Net + Joint MAP (4⁶+ECC)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Neutral Indoor | 34.0% (6.4% R/O) | 88.0% (1.4% R/O) | 100.0% (0.0% R/O) | **100.0%** (0.0% R/O) | **100.0%** (0.0% R/O) |
| Warm Tungsten (2700K) | 16.0% (10.1% R/O) | 60.0% (5.0% R/O) | 100.0% (0.0% R/O) | **98.0%** (0.0% R/O) | **100.0%** (0.0% R/O) |
| Cool + Specular Glare | 18.0% (9.1% R/O) | 74.0% (4.0% R/O) | 98.0% (0.4% R/O) | **100.0%** (0.0% R/O) | **100.0%** (0.0% R/O) |
| Dim Shadow + ISO Noise | 2.0% (17.2% R/O) | 46.0% (7.5% R/O) | 98.0% (1.5% R/O) | **98.0%** (0.0% R/O) | **100.0%** (0.0% R/O) |
| Cross-Face Mixed + Jitter | 2.0% (23.0% R/O) | 18.0% (19.8% R/O) | 72.0% (18.8% R/O) | **100.0%** (0.0% R/O) | **100.0%** (0.0% R/O) |

## 2. Hard-Negative Rejection & Zero-Shot Real Cube Faces

- Synthetic Hard Negatives (faces/glasses/clutter) FP: **0/200 (0.00%)**
- Real User Webcam Non-Cube Sliding Crops FP: **17/590 (2.88%)**
- Zero-Shot `real_gan_white_warped.jpg`: **9/9** (`pred=UUUUUUUUU`, `valid_prob=1.0`)
- Zero-Shot `demo-calibrate-mode.jpg (Orange)`: **9/9** (`pred=LLLLLLLLL`, `valid_prob=1.0`)
- Zero-Shot `demo-calibrate-mode-success.jpg (Yellow)`: **9/9** (`pred=DDDDDDDDD`, `valid_prob=1.0`)
