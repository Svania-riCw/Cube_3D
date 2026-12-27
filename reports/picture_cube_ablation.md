# Blind 3D Picture Rubik's Cube — 50-Scramble Ablation Report

- **Test Sets**: 25 random 20-move scrambles on `art` (6 public-domain masterpieces) + 25 on `photo` (6 real-world photos) = **50 trials per regime**.
- **Zero Ground Truth**: Solver receives ONLY the 54 scrambled sticker patches (no target images, no scramble history).
- **Zero Leakage**: `DeepSeamNet` was trained exclusively on 129 disjoint Picsum images (`data/picture_cube_train/`).

## Ideal Flush (bezel=0px)

| Method | Exact 54/54 | 6/6 Center Ori | Per-Sticker Acc | Supercube Solvable | Avg Time |
|---|---:|---:|---:|---:|---:|
| Lab Border L2 (No ECC) | **100.0%** | 100.0% | 100.00% | 100.0% | 55.1 ms |
| MGC (No ECC) | **100.0%** | 100.0% | 100.00% | 100.0% | 173.5 ms |
| MGC + Supercube ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 176.1 ms |
| MGC + ConvNeXt Semantic + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 285.3 ms |
| DeepSeamNet + Semantic + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 661.4 ms |
| Hybrid (LI-MGC + DeepSeam + Semantic) + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 950.3 ms |
| LI-MGC (Lighting-Invariant) + Semantic + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 427.0 ms |

## Physical Bezel (bezel=6px/side, 12px gap)

| Method | Exact 54/54 | 6/6 Center Ori | Per-Sticker Acc | Supercube Solvable | Avg Time |
|---|---:|---:|---:|---:|---:|
| Lab Border L2 (No ECC) | **0.0%** | 0.0% | 94.44% | 50.0% | 49.9 ms |
| MGC (No ECC) | **50.0%** | 50.0% | 99.07% | 50.0% | 177.3 ms |
| MGC + Supercube ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 180.0 ms |
| MGC + ConvNeXt Semantic + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 285.1 ms |
| DeepSeamNet + Semantic + ECC | **50.0%** | 50.0% | 99.07% | 100.0% | 662.3 ms |
| Hybrid (LI-MGC + DeepSeam + Semantic) + ECC | **50.0%** | 50.0% | 99.07% | 100.0% | 953.8 ms |
| LI-MGC (Lighting-Invariant) + Semantic + ECC | **100.0%** | 100.0% | 100.00% | 100.0% | 445.6 ms |

## Hard Bezel + Per-Face Lighting Shift

| Method | Exact 54/54 | 6/6 Center Ori | Per-Sticker Acc | Supercube Solvable | Avg Time |
|---|---:|---:|---:|---:|---:|
| Lab Border L2 (No ECC) | **12.0%** | 16.0% | 93.04% | 34.0% | 55.0 ms |
| MGC (No ECC) | **28.0%** | 28.0% | 96.26% | 48.0% | 173.4 ms |
| MGC + Supercube ECC | **42.0%** | 42.0% | 95.78% | 100.0% | 177.4 ms |
| MGC + ConvNeXt Semantic + ECC | **40.0%** | 40.0% | 98.15% | 100.0% | 289.3 ms |
| DeepSeamNet + Semantic + ECC | **52.0%** | 52.0% | 99.07% | 100.0% | 664.2 ms |
| Hybrid (LI-MGC + DeepSeam + Semantic) + ECC | **64.0%** | 64.0% | 99.33% | 100.0% | 947.4 ms |
| LI-MGC (Lighting-Invariant) + Semantic + ECC | **94.0%** | 94.0% | 99.81% | 100.0% | 440.1 ms |
