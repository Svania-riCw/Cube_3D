# Third-Party Notices, Open-Source Weights & Asset Attributions

This project (**CUBE · 方寸世界**) is developed as an academic **IML & CV Project** for research and coursework demonstration. In accordance with open-source community norms, this file explicitly lists all **open-source pretrained weights**, **upstream codebases & libraries**, **public datasets**, and **3D/visual assets** used in this repository, along with their licenses and modification scope.

> **Important Usage & Non-Commercial Notice**
> Our original source code is released under the **MIT License** (see [LICENSE](LICENSE)). However, several third-party dependencies, pretrained models, and 3D heritage datasets carry **non-commercial (`CC BY-NC 4.0`, NVIDIA non-commercial)** or **copyleft (`AGPL-3.0`, `GPL-2.0`, `ODbL 1.0`)** terms. Any redistribution or derivative use must comply with the licenses of the respective components listed below.

---

## 1. Open-Source Pretrained Models & Weights

We strictly distinguish **open-source pretrained weights** from **our own from-scratch / zero-weight modules**:

| Model / Backbone | Upstream Source | License | Distributed in Repo? | How Used in This Project |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen3-VL-4B-Instruct** | [QwenLM / HuggingFace](https://huggingface.co/Qwen) | Apache-2.0 | **No** | Used **strictly frozen** as the visual feature extractor for VLM spatial memory & `Cross54` (`scripts/cross54_*.py`, `scripts/train_cross54.py`). No Qwen weights are modified or redistributed. |
| **Depth Anything V2 (Small / Large)** | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | Apache-2.0 (Small) / CC-BY-NC-4.0 (Large) | **No** | Reference 2.5D depth baseline (`src/picture_relief.py`) and offline teacher generating pseudo-depth labels for `TinyDepthNetV3` Stage-2 distillation (`scripts/prepare_depth_v3.py`). |
| **Depth Anything 3 Large (`DA3-LARGE`)** | [depth-anything/DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE) | CC-BY-NC-4.0 | **No** | Offline depth & camera initialization during construction of photo-inferred 3D heritage atlas meshes (`demo/CUBE.md`). |
| **SegFormer-B2 (ADE20K)** | [nvidia/segformer-b2-finetuned-ade-512-512](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) | NVIDIA Source Code License (Non-Commercial) | **No** | Offline building / sky / ground semantic segmentation during photo-inferred 3D atlas construction. |
| **Ultralytics YOLOv8n-pose** | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | Fine-tuned checkpoints only (`models/cube_pose_best.pt`, `models/cube_triface_best.pt`) | Fine-tuned on synthetic + hard-negative cube datasets for 4-corner single-face and 7-keypoint tri-face pose detection (`src/cv_engine.py`, `src/triface_engine.py`). |
| **ConvNeXt-Tiny (ImageNet-1K)** | [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) / [TorchVision](https://github.com/pytorch/vision) | MIT / BSD-3-Clause | Fine-tuned checkpoint (`models/cube_color_roi_best.pt`) | Backbone for our 3×3 inset `RoIAlign` dual-head sticker color & validity network (`src/neural_color_net.py`) and optional picture-cube semantic encoder (`src/picture_encoder.py`). |
| **ResNet-18 (ImageNet-1K)** | [TorchVision](https://github.com/pytorch/vision) | BSD-3-Clause | Fine-tuned checkpoints (`models/deep_seam_scorer.pt`, `models/cube_nocs_best.pt`) | Backbone for `DeepSeamNet` (`src/deep_seam_net.py`) and experimental `NOCS` FPN (`src/nocs_cube_net.py`). |
| **DINOv2** | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 | Adapted head (`models/picture_dino.pt`) | Visual descriptor adaptation for picture-cube & heritage orthographic jigsaw experiments. |

### Modules Trained From Scratch / Zero Pretrained Weights (Original Work)
- **`Cross54-Faces` (`scripts/cross54_faces.py`, 19,458 params)** & **`Cross54-Temporal` (`scripts/train_cross54.py`, 56,572 params)**: Built and trained completely from scratch on top of frozen Qwen3-VL visual features (no pretrained weights inside the spatial reasoning head).
- **`TinyDepthNetV3` — Stage-1 `Scratch` (`scripts/train_depth_v3.py`, 2.81M params)**: 5-stage RGB U-Net trained **from scratch with zero pretrained weights** using GPU-rendered Z-buffers from 60+ 3D `.glb` sites + real RGB-D sensor data (`NYU-Depth v2` & `DIODE`). *(Note: Stage-2 `Distill` is initialized from `Scratch` and additionally supervised by Depth Anything V2-S teacher pseudo-labels.)*
- **Classical / Geometric CV Modules (Zero Weights)**: Subpixel 16-point grid refiner & `SE(3)` Lie-group filter (`src/geometry_refiner.py`), Rank-1 AltProj-RPCA specular removal & Brown-Lowe gain compensation (`src/photometric_fusion.py`), Illumination-Invariant Centered MGC (`LI-MGC`) + 4⁶ Topology Compass + Supercube 4-invariant ECC (`src/picture_cube_solver.py`, `src/supercube_model.py`), Pure 3D Clay Geometry Jigsaw Solver (`continuum/app.js`), White-Patch CIE Lab + Hungarian 6×9 color assignment (`src/color_solver.py`), and Group-Theory Ridge TTA (`src/neural_tta.py`).

---

## 2. Upstream Codebase & Open-Source Libraries

| Project / Library | Upstream URL | License | License File / Notes |
| :--- | :--- | :--- | :--- |
| **qbr** (Upstream Rubik's Cube scanner base) | https://github.com/kkoomen/qbr | MIT | Original copyright preserved in [LICENSE](LICENSE). |
| **Three.js (r170)** | https://github.com/mrdoob/three.js/tree/r170 | MIT | Full text in [demo/THIRD_PARTY.txt](demo/THIRD_PARTY.txt). |
| **ONNX Runtime Web** | https://github.com/microsoft/onnxruntime | MIT | Full text in [journey/ORT_LICENSE.txt](journey/ORT_LICENSE.txt). |
| **cubejs** | https://github.com/ldez/cubejs | MIT | Full text in [journey/CUBEJS_LICENSE.txt](journey/CUBEJS_LICENSE.txt). |
| **kociemba** (Herbert Kociemba two-phase solver) | https://github.com/muodov/kociemba | **GPL-2.0** | Python package installed via `requirements.txt` (not vendored). |
| **OpenCV (`opencv-python`)** | https://github.com/opencv/opencv | Apache-2.0 | Homography, `solvePnP`, optical flow, contour detection. |
| **PyTorch / TorchVision / SciPy / NumPy** | https://pytorch.org / https://scipy.org | BSD-3-Clause | Neural training/inference and Hungarian assignment (`linear_sum_assignment`). |
| **Fusion Pixel Font** (`ark-pixel`, `cubic-11`, `galmuri`) | https://github.com/TakWolf/fusion-pixel-font | OFL-1.1 / MIT | Licenses preserved in [continuum/fonts/LICENSES](continuum/fonts/LICENSES). |

---

## 3. Datasets, 3D Scans & Visual Media Credits

| Source | Provider / URL | License | Usage & Modification Notice |
| :--- | :--- | :--- | :--- |
| **Open 3D Architecture Dataset (`pinhole_1600`)** | FUNES.WORLD Research Team ([Website](https://funes.world/datasets/open-3d-architecture) / [HF](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset)) | **CC BY-NC 4.0** | Calibrated multi-view photos for 15 MVS photogrammetry heritage sites (e.g., Yuhuang Pavilion, Selimiye Mosque, Cendere Bridge, Fullerton, Detroit Observatory, Sri Mariamman Temple). Modified via PatchMatch MVS, Poisson meshing, texture baking, hole filling, normalization, and 9-piece cube slicing. Non-commercial use only; retain attribution and license link. |
| **NYU-Depth v2** | Nathan Silberman et al. ([NYU](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)) | Academic / Research | Real indoor RGB-D depth supervision for `TinyDepthNetV3`. |
| **DIODE** | Igor Vasiljevic et al. ([DIODE](https://diode-dataset.org/)) | MIT | Real indoor/outdoor LiDAR RGB-D depth supervision for `TinyDepthNetV3`. |
| **ETH3D** | ETH Zürich ([ETH3D](https://www.eth3d.net/datasets)) | CC BY-NC-SA 4.0 | Laser scan reference (`heritage/data/eth3d.json`) for MVS accuracy verification. |
| **LiDAR HD & BD ORTHO** | IGN France ([LiDAR HD](https://geoservices.ign.fr/lidarhd) / [BD ORTHO](https://geoservices.ign.fr/bdortho)) | Licence Ouverte 2.0 | Airborne laser point clouds & orthoimagery for European architectural sites. |
| **USGS 3DEP & NYS Orthoimagery** | USGS ([3DEP](https://www.usgs.gov/3d-elevation-program)) / NYS GIS ([Orthos](https://orthos.its.ny.gov/)) | Public Domain | Airborne LiDAR & orthoimagery for US architectural sites. |
| **OpenStreetMap** | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | **ODbL 1.0** | Building footprints, roads, and waterways for Shanghai landmarks and ShanghaiTech campus models. |
| **Ukiyo-e Prints** | Art Institute of Chicago ([sources.json](web/assets/picture_cube/edo/sources.json)) | CC0 / Public Domain | Six-face Ukiyo-e picture-cube gallery. |
| **World Map & Heritage Coordinates** | [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) & [UNESCO Datahub](https://data.unesco.org/explore/assets/whc001/) | Public Domain / Open Data | 3D globe / flat world map base layer and World Heritage coordinates. |
| **Wikimedia Commons & Individual Photos** | Various authors | CC BY / CC BY-SA / Public Domain | Per-image author, URL, and license are recorded in [continuum/atlas/credits.json](continuum/atlas/credits.json). |
| **Rubik's Cube Hand Photo Sample** | Cemrecan Yurtman ([Unsplash](https://unsplash.com/photos/a-person-holding-a-rubik-cube-in-their-hand-WMhJYL-cVZU)) | Unsplash License | Single-face illustration sample. |
