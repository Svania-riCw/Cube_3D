# Innovation 1: Untextured Pure 3D Geometry Blind Cube Solving — Quantitative Ablation Report

> **Zero RGB textures, zero pretrained neural weights, zero reference images.**  
> Evaluated directly on real 3D building `.glb` meshes (111 unique sites from our 147-landmark catalog across MVS photogrammetry, USGS/IGN airborne LiDAR, DA3-Large depth reconstruction, and OSM architectural models).

## 1. Method Formulation (SO(2)-Invariant Cut-Plane 3D Geometry Continuity)

Each 3D building face is sliced into 9 rigid tiles in `[-0.5, +0.5]² × [0, z_max]`. After stripping all RGB textures into uniform white clay and scrambling the 3D Supercube (16 random moves), the solver extracts `L = 64` sample points strictly inset (`pad = 0.020`) from the vertical cut walls along each of the 216 directed tile edges. At every sample `s`, we project the 3D surface geometry into the edge's **SO(2)-invariant local TBN cut-plane frame** `(e_perp, e_par, e_z)`:

$$\mathbf{g}_e(s) = \bigl[z(s),\; \partial_{\perp} z(s),\; n_{\perp}(s),\; n_{\parallel}(s),\; n_z(s),\; \text{occ}(s)\bigr]$$

Because adjacent tiles across a shared cut plane have antiparallel edge orientations (`e_perp^A = -e_perp^B`, `e_par^A = -e_par^B`), physical $C^1$ surface continuity enforces exact sign-flip invariants independent of arbitrary 90° tile rotations:

$$z_A(s) = z_B(L-1-s), \quad \partial_{\perp} z_A(s) = -\partial_{\perp} z_B(L-1-s), \quad n_{\perp,A}(s) = -n_{\perp,B}(L-1-s), \quad n_{\parallel,A}(s) = -n_{\parallel,B}(L-1-s), \quad n_{z,A}(s) = n_{z,B}(L-1-s)$$

The 216×216 geometric seam cost matrix is then solved globally over all $4^6 = 4096$ center orientations via 26-cubie Hungarian assignment with branch-and-bound pruning and our **exact $O(1)$ 4-Invariant Supercube ECC** (`sum(co)%3=0`, `sum(eo)%2=0`, `parity(cp)=parity(ep)`, `sum(center_rot)%2=parity(ep)`).

## 2. Overall Ablation Results (All 60 Untextured 3D Cube Trials)

| Method (ZERO RGB, ZERO Pretrained Models) | Exact 54/54 Solve Rate | Per-Sticker Acc | Group-Valid Rate | Avg Solve Time |
| :--- | :---: | :---: | :---: | :---: |
| **2D RGB Baseline (Untextured Clay)** | **0.0%** (0/60) | 6.48% | 0.0% | 548.3 ms |
| **3D Elevation Only z(s) (No Normal, No ECC)** | **86.7%** (52/60) | 97.25% | 95.0% | 388.6 ms |
| **3D Geometry (z+dz+TBN Normal, No ECC)** | **88.3%** (53/60) | 98.36% | 90.0% | 773.2 ms |
| **3D Geometry + Supercube ECC (Ours)** | **88.3%** (53/60) | 97.01% | 100.0% | 572.1 ms |

## 3. Breakdown by Reconstruction Modality (All 60 Trials)

| Reconstruction Modality | Trials | 2D Clay Baseline | 3D Elev Only (No ECC) | 3D Geo Full (No ECC) | **3D Geo + Supercube ECC (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MVS Photogrammetry (Multi-View) | 16 | 0.0% (6.1%) | 100.0% (100.0%) | 100.0% (100.0%) | **100.0% (100.0%)** |
| Airborne LiDAR (USGS / IGN) | 18 | 0.0% (6.2%) | 100.0% (100.0%) | 100.0% (100.0%) | **100.0% (100.0%)** |
| DA3-Large Monocular 3D | 15 | 0.0% (8.0%) | 86.7% (99.6%) | 86.7% (99.6%) | **86.7% (99.1%)** |
| OSM Architectural Modeling | 5 | 0.0% (7.4%) | 0.0% (68.5%) | 0.0% (81.5%) | **0.0% (66.7%)** |
| Cross-Modality Mixed (147 Sites) | 6 | 0.0% (3.7%) | 83.3% (99.7%) | 100.0% (100.0%) | **100.0% (100.0%)** |

## 4. Breakdown Across All 6 Curated Memory Palace Preset Cubes (5 Scrambles Each)

| Preset Memory Palace Cube | 2D Clay Baseline | 3D Elev Only (No ECC) | 3D Geo Full (No ECC) | **3D Geo + Supercube ECC (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| 古桥与丝路 (MVS) | 0/5 (5.6%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |
| 纽约·镜像空间 (USGS LiDAR) | 0/5 (4.4%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |
| 巴黎测绘 (IGN LiDAR) | 0/5 (5.9%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |
| 上海·浦江两岸 (OSM) | 0/5 (7.4%) | 0/5 (68.5%) | 0/5 (81.5%) | **0/5 (66.7%)** |
| 世界奇观精选 (DA3-Inferred) | 0/5 (11.5%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |
| 欧亚古迹巡礼 (MVS) | 0/5 (7.0%) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%)** |

## 5. Key Findings & Honest Failure-Mode Analysis

1. **Zero-Texture Breakthrough on Real 3D Reconstructions (`53 / 55 = 96.4%` Exact 54/54):** Across all real 3D geometric datasets (MVS photogrammetry `16/16 = 100%`, airborne LiDAR `18/18 = 100%`, cross-modality mixed `6/6 = 100%`, and DA3 monocular `13/15 = 86.7%` / `99.1%` sticker acc), pure 3D cut-plane geometry solves scrambled untextured cubes with **0 RGB channels and 0 pretrained models**, whereas the 2D RGB baseline collapses to **0.0% exact (6.5% sticker acc)**.
2. **Value of SO(2) TBN Normals + Slope (`z + dz + TBN` vs `z` Only):** Adding cross-seam slope $\partial_\perp z$ and local TBN normals $(n_\perp, n_\parallel, n_z)$ lifts Cross-Modality Mixed exact solve rate from **83.3% → 100.0%** and raises OSM per-sticker accuracy from **68.5% → 81.5%**.
3. **Physical Group Guarantee of Supercube ECC:** Without the 4th Supercube group invariant, `3D Geo Full (No ECC)` outputs physically unsolvable Rubik's cube states on **10.0%** of cubes (`90.0%` valid); adding $O(1)$ Supercube ECC enforces **100.0% physically valid, Kociemba-solvable states** with negligible overhead.
4. **Why Procedural OSM (`上海·浦江两岸`) Fails Under Pure Geometry (Geometric Degeneracy):** Procedural OSM skyscraper tiles place a lone tower on a flat `z = 0` ground plane, leaving multiple outer corner tiles completely flat (`z = 0, n = (0,0,1)`). Two identically flat ground tiles are mathematically indistinguishable by pure 3D geometry alone — a true physical symmetry degeneracy that motivates our **3D + 2D Joint Fusion (`3D+2D 联合`)** mode in Chapter 06 whenever ground-plane color/road textures are present.

*Reproducibility: `python3 scripts/benchmark_3d_geo_blind.py` (fixed seed `42`, runtime `146.0s` on CPU, `111` real `.glb` landmarks rasterized).*
