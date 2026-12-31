<div align="center">

# CUBE · 方寸世界

**IML & CV Project · 把 147 座真实三维世界建筑折叠进一颗魔方 — 端到端机器学习 × 计算机视觉 × VLM 空间记忆 × WebGL 2 交互系统**

*An IML & CV Project: from a single physical Rubik's Cube to 2D blind jigsaw, 2.5D neural relief, real 3D photogrammetry & pure clay geometry solving.*

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Third-Party Notices](https://img.shields.io/badge/Third--Party-Attributions_%26_Licenses-orange.svg)](THIRD_PARTY_NOTICES.md)
[![Project](https://img.shields.io/badge/ShanghaiTech-IML%26CV_Project-0F766E.svg)](#)
[![WebGL 2](https://img.shields.io/badge/Demo-Offline_Single--File_HTML-7C3AED.svg)](demo/CUBE.md)

<br/>

<img src="demo/CUBE_Studio.jpg" width="49%" alt="CUBE 3D Studio Home" />
<img src="demo/CUBE_CV.jpg" width="49%" alt="CUBE 3D CV Pipeline Overview" />

</div>

---

## 目录

- [项目主线：一局魔方的六次升维](#项目主线一局魔方的六次升维)
- [核心技术与架构图](#核心技术与架构图)
  - [1. Cross54-Faces：19.5K 参数 VLM 空间记忆与软寻址](#1-cross54-faces195k-参数-vlm-空间记忆与软寻址)
  - [2. TinyDepthNetV3：2.81M 轻量 5 级 U-Net 自训与蒸馏](#2-tinydepthnetv3281m-轻量-5-级-u-net-自训与蒸馏)
  - [3. 实时摄像头双路线与无原图 2D/3D 盲拼](#3-实时摄像头双路线与无原图-2d3d-盲拼)
- [原创自研模块 vs. 开源预训练权重清单（完全透明）](#原创自研模块-vs-开源预训练权重清单完全透明)
- [快速开始（免环境离线体验 / 本地实拍）](#快速开始免环境离线体验--本地实拍)
- [项目目录结构](#项目目录结构)
- [开源协议、第三方致谢与学术引用（BibTeX）](#开源协议第三方致谢与学术引用bibtex)

---

## 项目主线：一局魔方的六次升维

《CUBE · 方寸世界》用**同一局真实魔方的打乱与复原**，将计算机视觉从 2D 识别一路推进到真 3D 几何重建与沉浸漫游，并支持将全球 147 处三维建筑（含上海地标与上海科技大学校园）封存为随身**「记忆宫殿」**：

| 章节 | 主题 | 核心 CV / 图形学内容 | 交互体验 |
| :---: | :--- | :--- | :--- |
| **01** | **识别魔方** | `YOLOv8n-pose` 4 角点透视拉正 + `ConvNeXt-Tiny` 3×3 `RoIAlign` 读色 + 16 交点 `SE(3)` 位姿 + 秩-1 `AltProj-RPCA` 去高光 | 实时摄像头自动录入、6 色校准、CV 视窗三联图 |
| **02** | **VLM 空间记忆与复原** | 冻结 `Qwen3-VL` + 自研 **`Cross54-Faces`（19.5K）** 拓扑发现、9 轮因子图消息传递与 54-Query Cross-Attention；层先法 / Kociemba 双求解 | 自由旋转视频 10/10 复测回放、`VLM 架构介绍` 交互弹窗 |
| **03** | **2D 图案超级魔方盲拼** | **无原图、无打乱历史**：光照不变中心化 `LI-MGC` + 4⁶ 拓扑罗盘 + 超级魔方 4 项群论不变量 ECC | 一键叠加 `+6px 物理黑缝` 与 `+跨面光照偏移`，实时 PK 基线 RGB L2 |
| **04** | **2.5D 单目深度浮雕** | 自研 **`TinyDepthNetV3`（2.81M）** 5 级 U-Net（零预训练自训 vs. DA2-S 蒸馏），探讨 $z=f(x,y)$ 单值高度膜的背面遮挡局限 | 同屏对比 `DA2 (335M)` / `蒸馏 v3` / `自训 v3` / `传统 CV`、`U-Net 架构介绍` 弹窗 |
| **05** | **真 3D 遗迹重建** | PatchMatch MVS 多视图立体匹配 + Poisson 曲面重建 + 实拍纹理烘焙（15 处摄影测量 + 38 处激光点云） | 实拍 / 点云 / 网格切换，**第一人称穿过真德雷古桥洞** |
| **06** | **3D 地球、白模盲拼与记忆宫殿** | 剥离全部 RGB 纹理，纯靠 **3D 高程剖面 + 坡度 + TBN 法向 + ECC** 完成 54 块纯白模几何盲拼 | 3D 地球任选 6 处世界封存魔方、纯白模/实景漫游、上科大校园航线 |

<div align="center">
<img src="demo/CUBE_Map.jpg" width="49%" alt="3D World Map and Memory Palace" />
<img src="demo/CUBE_ShanghaiTech.jpg" width="49%" alt="ShanghaiTech Campus 3D Model" />
</div>

---

## 核心技术与架构图

### 1. `Cross54-Faces`：19.5K 参数 VLM 空间记忆与软寻址

在冻结的 `Qwen3-VL` 视觉特征之上，我们设计并从零训练了极轻量的 **`Cross54-Faces`**（仅 **19,458** 个可训练参数，源码见 [scripts/cross54_faces.py](scripts/cross54_faces.py)，完整实验报告见 [reports/cube_vlm/spatial54/cross54/README.md](reports/cube_vlm/spatial54/cross54/README.md)）：

<div align="center">
<img src="demo/Figure_VLM_Cross54_CVPR.png" width="96%" alt="Figure 2: Cross54-Faces Architecture" />
</div>

- **蓝色模块（2,178 参数）— 统计拓扑发现 + 9 轮可微因子图消息传递**：
  - 训练前通过无监督颜色共现残差（`fit_graph`，12,288 次合法打乱）**自动恢复 12 条棱（二元）+ 8 个角（三元）的 3D 依赖图**，无需手写棱角坐标表；
  - 在因子图上展开 **9 轮可微消息传递（Loopy BP GNN）**，学习棱/角兼容度张量（`edge`, `corner`）及每轮阻尼增益（`gain`），直接输出 6 面各自的 4 旋转概率 $P(r_f)\in\Delta^4$，彻底取代 $4^6 = 4096$ 穷举。
- **橙色模块（17,280 参数）— 54-Query Cross-Attention 软寻址**：
  - 54 个可学习标准槽位查询 $Q\in\mathbb{R}^{54\times 64}$ 与按 $P(r_f)$ 混合的动态位置键 $K$ 计算归一化注意力 $A=\operatorname{softmax}(30\hat{Q}\hat{K}^\top)$，一步加权读出 $\hat{y}=A\cdot V$，**前向推理零硬编码地址表**。
- **核心实测与消融（评测阶段关闭 4⁶ 搜索、合法性过滤与求解器修格）**：
  - **4,096 局全新随机打乱（任意面内旋转）**：**`3,989 / 4,096`（97.4%）** 直接 54/54 全对；**消融去掉 8 个三元角块依赖后暴跌至 `2 / 4,096`**，直接验证了三维角块拓扑推理的必要性；
  - **10 段原始真实 WebM 录屏（14 fps 重解码）**：首次确认 `8/10`，录像结束 **`10/10` 直接 54/54 全对**；
  - **浏览器端真实运行**：独立演示页 [demo/CUBE_Cross54.html](demo/CUBE_Cross54.html) 在 JS 中动态运行导出权重，与 PyTorch 逐格比对完全一致（`max |Δatt| < 2e-5`）；
  - **延伸对照（`Cross54-Temporal`，56.6K 参数，[scripts/train_cross54.py](scripts/train_cross54.py)）**：进一步去掉中心硬分面与转移表，在 512 颗未见配色仿真魔方上 Cross-Attention 来源定位命中 **`99.96%`**（51,683 / 51,705），但直接迁移旧实拍缓存仍受 sim-to-real 域差限制（0/10），故实拍演示以 19.5K 面朝向版为主力。

---

### 2. `TinyDepthNetV3`：2.81M 轻量 5 级 U-Net 自训与蒸馏

为将单目深度估计从 335M 大模型压缩至浏览器友好尺度，同时验证无预训练几何监督的能力，我们构建了 5 级对称编码器–解码器 **`TinyDepthNetV3`**（**2,813,644** 参数，比 `Depth Anything V2` 小 **119 倍**，源码见 [scripts/train_depth_v3.py](scripts/train_depth_v3.py)）：

<div align="center">
<img src="demo/Figure_TinyDepthNetV3_UNet_CVPR.png" width="96%" alt="Figure 3: TinyDepthNetV3 U-Net Architecture" />
</div>

- **架构**：RGB `192×192` 输入 → 5 级残差下采样 Encoder（`96²×24 → 6²×208`，在 `12²` 引入 `d=2` 空洞残差块获取全局透视）→ 4 级镜像上采样 Decoder + 水平跳跃连接（`⊕`）→ `PixelShuffle ×2 + Sigmoid` 输出高锐度深度图。
- **三项复合几何损失**：$L = L_1(p,y) + 0.12\,L_{\text{normal}}(\hat{n}_p, \hat{n}_y) + 0.36\sum_{s\in\{1,4,12\}} L_{\text{grad}}(s)$（兼顾绝对远近、表面法向挺拔度与多尺度边缘台阶）。
- **严格区分的两阶段实验（指标见 [continuum/depth/metrics.json](continuum/depth/metrics.json)）**：

| 版本 | 参数量 | 监督数据来源 | 27 处未见 GLB 建筑 (`r`) | 24 张图库 (`r` vs DA2) | 实拍照片 (`r` vs DA2) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`TinyDepthNetV3 · Scratch`** | 2.81M | **零预训练**：60+ GLB Z-Buffer 渲染 + NYU-v2 + DIODE | **0.918** | 0.497 | 0.779 |
| **`TinyDepthNetV3 · Distill`** | 2.81M | `Scratch` 初始化 + 9,000+ `DA2-S` 自然图伪标签混合微调 | **0.917** | **0.743** | **0.859** |

---

### 3. 实时摄像头双路线与无原图 2D/3D 盲拼

- **高速实时摄像头路线（[src/cv_engine.py](src/cv_engine.py)）**：`YOLOv8n-pose` 4 角点定位与透视矫正 → 16 交点亚像素网格精定位 + `SE(3)` 李群平滑滤波（[src/geometry_refiner.py](src/geometry_refiner.py)）→ 秩-1 `AltProj-RPCA` 去高光与跨面曝光均衡（[src/photometric_fusion.py](src/photometric_fusion.py)）→ `ConvNeXt-Tiny` 3×3 内缩 `RoIAlign` 双头识别 + 群论自监督在线 TTA（[src/neural_color_net.py](src/neural_color_net.py), [src/neural_tta.py](src/neural_tta.py)）→ White-Patch CIE Lab + 6×9 匈牙利全局配色（[src/color_solver.py](src/color_solver.py)）→ AR 闭环跟拧教练（[src/closed_loop_coach.py](src/closed_loop_coach.py)）。
- **无原图 2D/3D 超级魔方盲拼（[src/picture_cube_solver.py](src/picture_cube_solver.py), [src/supercube_model.py](src/supercube_model.py)）**：
  - 2D 图案盲拼（50 局随机打乱）：无缝 **100%**、12px 物理黑缝 **100%**、黑缝 + 跨面光照偏移 **94.0%** 整局 54/54 全对（单贴纸 **99.81%**，约 285 ms）；
  - 3D 纯白模盲拼：剥离全部 RGB 纹理，在 216 条有向接缝上采样高程、坡度与切空间法向（TBN），结合超级魔方群论可达性复原全部 54 块三维建筑碎片。

---

## 原创自研模块 vs. 开源预训练权重清单（完全透明）

为严格遵守开源社区透明与署名规范，下表完整标注项目中**哪些模块使用了开源预训练权重、哪些为本项目零预训练/自研实现**（完整许可条款与数据集来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：

| 模块 / 功能 | 权重来源分类 | 所用开源权重 / 基座 | 对应协议 | 说明 |
| :--- | :---: | :--- | :--- | :--- |
| **`Cross54-Faces` (19.5K)** / **`Cross54-Temporal` (56.6K)** | **自研从零训练**（外接冻结 VLM 特征） | 冻结 `Qwen3-VL-4B-Instruct`（仅特征提取，仓库**不分发**权重） | Apache-2.0 | 拓扑发现、9 轮消息传递与 Cross-Attention 头 100% 自研自训 |
| **`TinyDepthNetV3 · Scratch` (2.81M)** | **100% 零预训练从零训练** | 无预训练权重（数据：GLB Z-Buffer + NYU-v2 + DIODE） | MIT（代码） | 独立验证纯几何监督上限（未见建筑 `r = 0.918`） |
| **`TinyDepthNetV3 · Distill` (2.81M)** | **知识蒸馏** | 教师：`Depth Anything V2-Small`（仓库**不分发**教师权重） | Apache-2.0 | 由 `Scratch` 初始化后蒸馏自然图深度先验 |
| **实时魔方角点定位 (`cube_pose_best.pt`)** | **基于开源微调** | `Ultralytics YOLOv8n-pose` | **AGPL-3.0** | 在自制合成 + 硬负样本魔方角点集上微调 |
| **魔方 9 格颜色与真伪识别 (`cube_color_roi_best.pt`)** | **基于开源微调** | `ConvNeXt-Tiny` (ImageNet-1K, TorchVision) | MIT / BSD-3 | 自研 3×3 内缩 `RoIAlign` + 全局上下文双头架构 |
| **接缝判别 (`deep_seam_scorer.pt`) / 实验 NOCS** | **基于开源微调** | `ResNet-18` (ImageNet-1K, TorchVision) | BSD-3-Clause | 自监督黑缝/光照接缝判别与实验性 NOCS |
| **离线 3D 照片推断建筑资产准备** | **离线调用开源模型** | `Depth Anything 3 Large` + `SegFormer-B2 ADE20K`（**不分发**权重） | CC-BY-NC-4.0 / NVIDIA NC | 仅用于离线生成 87 处照片推断类教学演示网格 |
| **LI-MGC 盲拼 / 纯 3D 白模盲拼 / RPCA / 16 点 SE(3) / 匈牙利配色 / 群论 TTA** | **纯原创算法（零权重）** | 无任何深度学习预训练权重 | MIT | 经典计算机视觉、凸优化、群论与几何求解 |

---

## 快速开始（免环境离线体验 / 本地实拍）

### 方式 A：零安装、浏览器双击体验（推荐快速浏览）
- **Cross54 空间记忆交互实验页**：直接用 Chrome / Edge 打开 [demo/CUBE_Cross54.html](demo/CUBE_Cross54.html)（浏览器内置 JS 实时跑 19.5K 权重）。
- **CV 原理互动讲解页**：直接打开 [demo/CUBE_CV_Guide.html](demo/CUBE_CV_Guide.html)。
- **完整六章离线交互展**：在本地构建完整离线单文件（需 Node.js）：
  ```bash
  cd continuum && npm install && cd ..
  node continuum/build.mjs          # 生成离线单文件 demo/CUBE.html
  ```

### 方式 B：本地完整服务（含实时摄像头扫描魔方）
```bash
git clone https://github.com/Svania-riCw/Cube_3D.git
cd Cube_3D
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt

# 可选：启用 YOLOv8n-pose 实时角点检测与 ConvNeXt-RoI 神经网络读色
pip install ultralytics torch torchvision

# 启动《方寸世界》六章交互展（默认访问 http://127.0.0.1:8765/cube）
./run_cube.sh
# 或启动经典单页扫描工作台（http://127.0.0.1:8765/）
python3 run_web.py
```

---

## 项目目录结构

```text
├── run_web.py / run_cube.sh          # 本地 Web 服务与一键启动脚本
├── THIRD_PARTY_NOTICES.md            # 开源权重、依赖库、数据集与 3D 资产完整署名清单
├── continuum/                        # 《方寸世界》六章前端源码、双主题 CSS 与单文件打包器
│   ├── index.html / app.js           # 六章交互逻辑、3D 地球、白模漫游、VLM & U-Net 架构弹窗
│   ├── cinema.css / pixel.css        # 暗色电影风（默认）与像素风双主题
│   ├── depth/                        # TinyDepthNetV3 导出的深度图集与评测指标 (metrics.json)
│   ├── atlas/                        # 147 处建筑目录、校验记录与逐图署名 (credits.json)
│   └── launch/                       # Cross54 独立实验页构建与 PyTorch 一致性校验脚本
├── scripts/                          # 训练、蒸馏、评测与复现脚本
│   ├── cross54_faces.py              # Cross54-Faces (19.5K)：共现建图 + 9 轮 BP + 54Q Cross-Attn
│   ├── train_cross54.py              # Cross54-Temporal (56.6K)：无地址表时序 24×24 传播 + Self-Attn
│   ├── infer_cross54.py              # 原始 WebM 14 fps 离线完整推理脚本
│   ├── prepare_depth_v3.py           # GLB Z-Buffer 渲染与 DA2-S 蒸馏伪标签准备
│   └── train_depth_v3.py             # TinyDepthNetV3 (2.81M) Scratch & Distill 训练 + ONNX 导出
├── src/                              # 后端 CV / 几何 / 求解核心引擎
│   ├── cv_engine.py                  # YOLOv8n-pose / 16 点精定位 / RPCA / RoI-Net / AR 教练主控
│   ├── neural_color_net.py           # ConvNeXt-Tiny 3×3 RoIAlign 双头颜色与真伪网络
│   ├── geometry_refiner.py           # 16 交点亚像素网格 + 16 点 PnP + SE(3) 李群滤波
│   ├── photometric_fusion.py         # 秩-1 AltProj-RPCA 去高光与跨面多视图增益补偿
│   ├── picture_cube_solver.py        # 无原图 2D 超级魔方盲拼（LI-MGC + 4⁶ 拓扑罗盘 + ECC）
│   ├── supercube_model.py            # 3D 超级魔方刚体运动学与 4 项群论不变量校验
│   ├── color_solver.py               # White-Patch 白平衡 + CIE Lab 6×9 匈牙利全局配色
│   ├── neural_tta.py                 # 群论自监督在线域适应（Group-Theory Ridge TTA）
│   └── web_server.py                 # 多线程 HTTP / MJPEG 视频流与 REST API 服务
├── models/                           # 项目微调权重（不含 Qwen/DA2/DA3/SegFormer 大模型权重）
├── reports/cube_vlm/spatial54/       # Cross54 与 VLM 空间记忆完整实验报告与 JSON 记录
└── demo/                             # 架构图 (SVG/PNG)、独立演示页与文档说明
```

---

## 开源协议、第三方致谢与学术引用（BibTeX）

- **代码许可**：本项目原创代码遵循 [MIT License](LICENSE)，底层扫描器框架致谢并基于 [kkoomen/qbr](https://github.com/kkoomen/qbr)（MIT License）重构扩展。
- **第三方与非商业声明**：3D 建筑实拍素材来自 **FUNES.WORLD Open 3D Architecture Dataset**（`CC BY-NC 4.0`，**仅限非商业用途**）；地图建筑轮廓来自 **© OpenStreetMap contributors**（`ODbL 1.0`）；前端依赖 **Three.js r170**、**ONNX Runtime Web**、**cubejs**（均为 MIT）与 **Fusion Pixel Font**。所有第三方组件、开源模型权重及逐张图片版权请务必查阅 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [continuum/atlas/credits.json](continuum/atlas/credits.json)。

### 参考文献（BibTeX）

如果本项目中的相关研究模块对你有帮助，请同时引用我们所依赖的上游开创性论文：

```bibtex
@software{qwen3vl,
  title  = {Qwen3-VL},
  author = {{Qwen Team}},
  url    = {https://github.com/QwenLM/Qwen3-VL},
  year   = {2025}
}

@misc{funes_open3d,
  title        = {Open 3D Architecture Dataset},
  author       = {{FUNES.WORLD Research Team}},
  howpublished = {\url{https://funes.world/datasets/open-3d-architecture}},
  note         = {CC BY-NC 4.0}
}

@inproceedings{yang2024depthv2,
  title     = {Depth Anything V2},
  author    = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}

@inproceedings{ronneberger2015unet,
  title     = {U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {MICCAI},
  year      = {2015}
}

@inproceedings{liu2022convnet,
  title     = {A ConvNet for the 2020s},
  author    = {Liu, Zhuang and Mao, Hanzi and Wu, Chao-Yuan and Feichtenhofer, Christoph and Darrell, Trevor and Xie, Saining},
  booktitle = {CVPR},
  year      = {2022}
}

@article{oquab2023dinov2,
  title   = {DINOv2: Learning Robust Visual Features without Supervision},
  author  = {Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and others},
  journal = {TMLR},
  year    = {2024}
}

@inproceedings{xie2021segformer,
  title     = {SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author    = {Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M. and Luo, Ping},
  booktitle = {NeurIPS},
  year      = {2021}
}

@software{jocher2023yolov8,
  title  = {Ultralytics YOLOv8},
  author = {Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing},
  url    = {https://github.com/ultralytics/ultralytics},
  year   = {2023}
}

@article{vasiljevic2019diode,
  title   = {DIODE: A Dense Indoor and Outdoor DEpth Dataset},
  author  = {Vasiljevic, Igor and Kolkin, Nick and Zhang, Shanyi and Luo, Ruotian and Wang, Haochen and Dai, Falcon Z. and Daniele, Andrea F. and Mostajabi, Mohammadreza and Basart, Steven and Walter, Matthew R. and Shakhnarovich, Gregory},
  journal = {arXiv preprint arXiv:1908.00463},
  year    = {2019}
}

@inproceedings{silberman2012nyu,
  title     = {Indoor Segmentation and Support Inference from RGBD Images},
  author    = {Silberman, Nathan and Hoiem, Derek and Kohli, Pushmeet and Fergus, Rob},
  booktitle = {ECCV},
  year      = {2012}
}
```
