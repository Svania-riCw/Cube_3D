# Cube 3D — 端到端网页版 3×3×3 魔方扫描与 3D 复原演示系统

[自由翻转六面识别进展 · VLM 训练、实拍对照与具身路线](reports/cube_vlm/spatial54/camera_v4/README.md)

## 方寸世界 · CV 课程演示

[VLM 空间记忆回放](demo/CUBE.html#vlm) · [12 秒片段](demo/CUBE_VLM.mp4) · [补扫截图](demo/CUBE_VLM.jpg) · [与 YOLO 的对照](reports/cube_vlm/spatial54/vlm_vs_yolo.md)

已安装空间模型的环境可用 `scripts/run_vlm_exhibit.sh` 启动[实时试拍](http://127.0.0.1:8876/cube#vlm)。普通启动和离线网页保留逐帧回放、补扫与 21 步复原演示。

运行 `python run_web.py --cube` 或 `./run_cube.sh`，在 [六章交互展](http://127.0.0.1:8765/cube) 中从原识别工作台进入颜色复原、图案盲拼、浮雕、建筑重建和世界地图。直接运行 `python run_web.py` 仍进入原版。

[离线网页](demo/CUBE.html) · [原图鉴 100 处](demo/CUBE_100.jpg) · [前 140 处](demo/CUBE_140.jpg) · [重建方法清单](demo/CUBE_Atlas.csv) · [世界地图](demo/CUBE_Map.jpg) · [102 秒 CV 短片 · 从角点定位到白模盲拼](demo/CUBE.mp4) · [影片预览](demo/CUBE_CV.jpg) · [演示说明](demo/CUBE.md)

## 山海六景 · 浮雕魔方

[31 秒 MP4](demo/Cube_3D_Shanhai.mp4) · [离线交互展映](demo/Cube_3D_Shanhai.html) · [本地运行和复验](demo/README.md) · [评测记录](reports/relief_notes.md)

运行 `./run_art.sh` 后打开 `http://127.0.0.1:8765/?art=1`，可打乱图案、盲拼六幅画，并在平面和三档浮雕之间切换。

基于 [kkoomen/qbr](https://github.com/kkoomen/qbr) 重构的端到端 Web 3D 魔方求解器：将**摄像头实时识别、6 色校准、实时 3D 魔方建模、手动修色与转动、层先法 / Kociemba 双引擎求解及逐步 3D 动画还原**全部整合在一个本地网页中。

## 核心特性

- **端到端网页体验**：无需先在 OpenCV 弹窗扫描再回终端看文字，扫描每一面后右侧 **3D 立体魔方**与左侧 **2D 展开图**实时同步填色；支持自由旋转魔方自动稳定录入，无需按固定顺序或手势摆放。
- **核心计算机视觉（CV）流水线**：
  - **单面 `YOLOv8n-pose` 4 角点检测（默认模式，RTX 4060 约 149 FPS）**：基于自定义权重 `models/cube_pose_best.pt`（含人脸/眼镜/室内杂物硬负样本与暗光域随机化训练）实时预测魔方正面 4 个有序角点，叠加光照无关的 **4 缝正交 3×3 网格物理校验**（过滤人脸、眼镜框、头发与背景误检）、3 帧光流防抖桥接及 5 帧稳态时域中值采样，兼容黑边、无贴纸与 GAN 圆形 Logo 魔方。
  - **亚像素 16 交点网格精定位 + SE(3) 李群 6DoF 位姿滤波**（[geometry_refiner.py](src/geometry_refiner.py)）：在 YOLO 4 角点基础上，于 288×288 扩展矫正域内检测 4 条内部接缝与 4 条外边缘，拟合全部 16 个 3×3 亚像素交点，执行 16 点 Levenberg-Marquardt `solvePnP` + 时序连续性 IPPE 消歧 + 速度自适应 SE(3) 李群滤波（稳态角抖动降至 ~0.77°，平滑度提升 **2.8×**），支持棋盘格相机内参标定（`scripts/calibrate_camera.py`）。
  - **多帧秩-1 AltProj-RPCA 高光剥离 + 跨面曝光均衡 Albedo UV 重建**（[photometric_fusion.py](src/photometric_fusion.py)）：对稳态连续矫正帧执行非凸秩-1 交替投影 RPCA，在 ~48 ms 内将移动镜面高光与漫反射贴纸分离（PSNR 较单帧提升 +5.1 dB，CIEDE2000 色差降低 46%）；6 面求解完成后执行 Brown & Lowe 跨面多视图增益补偿（跨面色差一致性提升 **+89%**），支持在 3D 舞台一键切换「贴图」查看去高光均衡后的真实魔方 UV 贴图，并在「CV 视窗」查看原图 / 高光残差 S / 漫反射 L 三联分解图。
  - **预训练 `ConvNeXt-Tiny` 多尺度 3×3 `RoIAlign` 双头识别 + 群论自监督 TTA**（[neural_color_net.py](src/neural_color_net.py) / [neural_tta.py](src/neural_tta.py)）：基于 `models/cube_color_roi_best.pt` 一次前向输出 **9×6 颜色概率分布**、**真伪有效度分数**（与 4 缝物理校验构成双重防误检防火墙）及每格香农熵不确定度；每次 6 面经魔方群论 ECC 验证可解后，自动用 54 格零人工标注伪标签触发 **259 维神经-光度混合 Ridge 在线域适应（Group-Theory Self-Supervised TTA）**，并可在「CV 视窗」高亮显示高不确定度与 ECC 自动纠错贴纸。
  - **全程 3D AR 闭环跟拧教练 + 稳像分层光流抓错重规划**（[closed_loop_coach.py](src/closed_loop_coach.py) / [ar_guide.py](src/ar_guide.py)）：在求解卡片点击「**AR 跟拧**」，利用 16 点 $SE(3)$ 平滑位姿在真实魔方视频上贴合投影 3D 旋转箭头（支持任意可见面与任意 90° 握持朝向）；结合单应性稳像 DIS 分层光流先验与 `RoI-Net` 软概率 Cayley 图 1-hop 状态解码，**拧对自动跳下一步，拧错当场抓包并毫秒级重新规划复原路径**。
  - **无原图 3D 图案超级魔方盲拼与复原仿真（Blind 3D Picture Supercube）**（[supercube_model.py](src/supercube_model.py) / [picture_cube_solver.py](src/picture_cube_solver.py) / [deep_seam_net.py](src/deep_seam_net.py)）：当魔方 6 个面为 6 张不同图像且**不提供任何原图与打乱历史**时，算法仅输入打乱后的 54 块独立贴纸图像，利用 **光照不变中心化 MGC（LI-MGC）**、冻结 `ConvNeXt-Tiny` 旋转不变语义特征（及可选自监督训练的 `DeepSeamNet` `models/deep_seam_scorer.pt`）、**3D 刚体棱块“拓扑罗盘”**（在 $4^6=4096$ 中心朝向空间内联合求解 6 中心 + 12 棱 + 8 角 6 缝匹配）与**全部 4 项超级魔方群论不变量 ECC**（棱翻转 mod 2、角扭转 mod 3、棱角置换同奇偶、中心旋转和与置换同奇偶），盲推 6 面复原目标图与 54 槽位状态表，并输出完整超级魔方还原步骤（Kociemba + 验证过的纯外层中心归正公式）；点击顶栏「**图案盲拼**」即可在 3D 舞台交互体验（50 次随机打乱评测：理想无缝 **100.0%**、12px 物理黑缝 **100.0%**、黑缝 + 跨面光照偏移 **94.0%** Exact 54/54 / **99.81%** 单贴纸准确率，单次 ~285 ms）。
  - **实验性无约束 3D NOCS 密集坐标 + 手部遮挡分割引擎**（[nocs_cube_net.py](src/nocs_cube_net.py) / `models/cube_nocs_best.pt`）：基于 ResNet18-FPN 预测 64×64 相机规范域 3D NOCS 坐标与无遮挡前景掩码，配合 RANSAC-PnP 与 54 槽位贝叶斯增量拼装（当前为纯合成预训练实验模块，尚未取代默认单面流水线，待补充真实手握魔方微调数据）。
  - **Lucas-Kanade 稀疏光流 + 4⁶ 几何 CSP 自由旋转填表**：通过稀疏光流追踪翻面方向并在线推导过渡朝向；6 面扫齐后由 4⁶ 群论约束回溯求解器（平均 ~16 ms）唯一锁定 6 面标准朝向。
  - **双路联合配色优化与群论纠错（Joint MAP Solver）**：优先将 `ConvNeXt-Tiny` 输出的 `48×6` 负对数似然代价矩阵（无神经网络环境时自动回退至无 Logo 白平衡 + 色度加权 CIE Lab 多模型）送入 `scipy.optimize.linear_sum_assignment` 6×9 匈牙利分配，并与魔方群论可解性联合搜索（支持自动纠正 1～4 格误判；误差过大时自动提示需重扫的可疑面）。
- **网页内引导式 6 色校准**：按 `C` 依次采样绿/红/蓝/橙/白/黄中心块，自动保存至 `~/.config/qbr/settings.json`，支持一键恢复默认配色。
- **Three.js 交互式 3D 魔方（含 Canvas 2D 降级渲染）**：
  - 鼠标拖拽 360° 旋转视角、滚轮缩放，一键切换正面 / 底面 / 背面视角。
  - 支持通过底部修色画笔点击 3D 魔方或 2D 展开图手动修色（未选画笔时点击 2D 展开图非中心贴纸也可循环切色）。
  - 支持按钮和键盘（`U / D / L / R / F / B`，加 `Shift` 逆时针）手动转动，以及一键随机打乱、清空与重置复原态。
- **双求解引擎（层先法 + Kociemba 最短解）与逐步动画播放**：
  - **层先法（默认，新手七步教学）**：按「底层十字 → 底层角块 → 中层棱块 → 顶层十字 → 顶层翻色 → 顶层角块归位 → 顶层棱块归位」分阶段展示，支持点击阶段快速跳转并查看口诀提示。
  - **Kociemba 二阶段最短解**：约 20 步极速还原，可与层先法一键切换对比。
  - 统一 5 键播放器（起点 / 上一步 / 求解·播放·暂停 / 下一步 / 终点），支持点击任意公式步跳转、`←` / `→` / `Space` 快捷键与 0.4x–2.5x 倍速调节。
- **多套可切换主题 & 离线零框架依赖**：默认搭载像素森林与蓝天白云主题（`pixel`），支持通过 `?theme=pixel|apple|y2k|default` 切换界面风格；后端基于 Python 标准库 `ThreadingHTTPServer`，前端本地内嵌 Three.js 与 OrbitControls，并在标签页后台时自动释放视频流连接。

## 快速开始

```bash
git clone git@github.com:Svania-riCw/Cube.git
cd Cube
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt

# 如需启用 YOLO（单面 4 角点 / 3D 三面 7 关键点）检测，请额外安装 ultralytics（含 PyTorch）
# pip install ultralytics

# 启动端到端网页版（默认打开 http://127.0.0.1:8765）
python3 run_web.py
```

常用启动参数：

```bash
python3 run_web.py --host 127.0.0.1     # 指定监听地址
python3 run_web.py --port 8765          # 指定端口
python3 run_web.py --camera 0           # 指定摄像头编号
python3 run_web.py --no-camera          # 不启用摄像头，纯 3D 模拟器模式
python3 run_web.py --no-browser         # 启动服务但不自动弹浏览器
```

界面主题切换：访问 `http://127.0.0.1:8765/?theme=pixel`（默认） / `apple` / `y2k` / `default`。

## 项目结构

```text
├── run_web.py                  # 端到端 Web 版启动入口
├── models/
│   ├── cube_pose_best.pt       # 单面 4 角点 YOLOv8n-pose 模型权重
│   ├── cube_color_roi_best.pt  # ConvNeXt-Tiny 多尺度 3×3 RoIAlign 9×6 颜色与真伪双头权重
│   ├── cube_nocs_best.pt       # ResNet18-FPN 密集 NOCS 3D 坐标与手部遮挡分割权重（实验性）
│   ├── deep_seam_scorer.pt     # 自监督 ResNet18 跨黑缝/跨光照接缝判别网络权重
│   └── cube_triface_best.pt    # 3D 三面 7 关键点 YOLOv8n-pose 模型权重
├── scripts/
│   ├── calibrate_camera.py     # 棋盘格相机内参标定脚本
│   ├── generate_yolo_dataset.py / generate_tri_face_dataset.py
│   ├── train_yolo_pose.py / train_tri_face_yolo.py / train_neural_color_net.py / train_nocs_cube.py / train_deep_seam_scorer.py
│   └── benchmark_cv_ablation.py / benchmark_neural_vs_baseline.py / benchmark_cv_flagship.py / benchmark_a1_a2.py / benchmark_picture_cube.py
├── src/
│   ├── web_server.py           # 多线程 HTTP 服务（MJPEG 视频流、矫正图、RPCA 三联图、图案盲拼与 JSON REST API）
│   ├── supercube_model.py      # 精确 3D 超级魔方刚体运动学仿真与全中心归正求解器
│   ├── picture_cube_solver.py  # 无原图 3D 图案魔方盲拼引擎（LI-MGC + ConvNeXt + 4⁶ 拓扑罗盘 + 超级魔方 ECC）
│   ├── deep_seam_net.py        # 轻量跨黑缝/跨光照接缝连续性网络（DeepSeamNet）
│   ├── cv_engine.py            # 摄像头扫描引擎（YOLO / 16点精定位 / RoI-Net / RPCA / AR 闭环教练）
│   ├── closed_loop_coach.py    # 稳像分层光流 + 神经概率 Cayley 图闭环跟拧与拧错重规划
│   ├── nocs_cube_net.py        # ResNet18-FPN 密集 NOCS + 手部遮挡分割与 54 槽位增量 3D 重建（实验性）
│   ├── geometry_refiner.py     # 16 交点亚像素网格精定位、16 点 PnP 与 SE(3) 李群位姿滤波
│   ├── photometric_fusion.py   # 多帧秩-1 AltProj-RPCA 去高光与跨面多视图曝光增益补偿
│   ├── neural_color_net.py     # ConvNeXt-Tiny 3×3 RoIAlign 双头网络与 Neural Joint MAP 求解器
│   ├── neural_tta.py           # 群论自监督在线域适应（Group-Theory Ridge TTA）与不确定度熵计算
│   ├── triface_engine.py       # 7 关键点三面单应性矫正、手部遮挡评估、三维手性校验与 7 点 solvePnP
│   ├── ar_guide.py             # 4 点 IPPE+LM solvePnP 6DoF 姿态估计与相机内参加载
│   ├── cube_topology.py        # 魔方三维法向量、网格旋转与光流过渡朝向推导
│   ├── color_solver.py         # 无 Logo 白平衡与 CIE Lab 6×9 匈牙利全局配色优化
│   ├── orientation_solver.py   # 4⁶ 几何 CSP + 群论 6 面朝向求解器
│   ├── joint_cube_solver.py    # 联合颜色纠错（ECC）+ 4⁶ 朝向 MAP 求解器
│   ├── cube_model.py           # 3D 魔方数学模型、状态校验、随机打乱与 Kociemba 求解
│   ├── lbl_solver.py           # 七步层先法（LBL）求解引擎
│   ├── colordetection.py       # CIE Lab / CIEDE2000 颜色匹配
│   ├── helpers.py              # 色彩空间转换与 CIEDE2000 计算
│   ├── config.py               # 本地配置读写（~/.config/qbr/settings.json）
│   └── qbr.py                  # 保留的原版 CLI 入口
└── web/
    ├── index.html              # 单页应用主界面
    ├── style.css               # 基础布局与极简浅色样式
    ├── themes/                 # 可切换界面主题（pixel.css 默认 / apple.css / y2k.css）
    ├── cube3d.js               # Three.js 3D 魔方渲染、动画与 Canvas 2D 降级兼容
    ├── app.js                  # 扫描、校准、修色、求解与播放器交互逻辑
    └── vendor/                 # 本地内嵌 Three.js 与 OrbitControls
```

## License

MIT License (based on [kkoomen/qbr](https://github.com/kkoomen/qbr)).
