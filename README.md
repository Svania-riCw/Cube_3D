# Cube 3D — 端到端网页版 3×3×3 魔方扫描与 3D 复原演示系统

基于 [kkoomen/qbr](https://github.com/kkoomen/qbr) 重构的端到端 Web 3D 魔方求解器：将**摄像头 OpenCV 识别、6 色校准、实时 3D 魔方建模、手动修色与转动、Kociemba 算法求解及逐步 3D 动画还原**全部整合在一个本地网页中。

## 核心特性

- **端到端网页体验**：无需先在 OpenCV 弹窗扫描再回终端看文字，扫描每一面后右侧 **3D 立体魔方**实时填色。
- **核心计算机视觉（CV）流水线**：
  - **💎 2 拍三面 3D 重建（7 关键点 `YOLOv8n-pose`，RTX 4060 实时 152.9 FPS）**：自定义 7 关键点等轴测检测模型（`models/cube_triface_best.pt`，6.5 MB，验证集 Box/Pose mAP=1.000），同时预测可见 3 面的 7 个 3D 顶点，同步执行 **3 平面单应性矫正**、**7 点非共面 `solvePnP`（中位旋转误差 `1.31°`，较单面 4 点提升 4.7×）**与**右手系手性校验**，仅拍两个对角镜头即可唯一重建 6 面完整状态。
  - **📸 真实魔方照片 UV 贴图 + 多帧去反光/去遮挡融合**：对每面连续矫正帧做**时域 40 分位融合 + CIE Lab L 通道 CLAHE**，自动抹除移动反光和手指遮挡，并按标准 `URFDLB` 朝向实时 UV 映射到 Three.js 3D 魔方的 54 块独立贴纸上——你的真实魔方照片（含 GAN 中心 Logo）会随 3D 复原动画一起转动，一键切换纯色/真实贴图。
  - **单面 YOLOv8n-pose 4 角点检测（149+ FPS，支持「2拍三面 / 单面YOLO / OpenCV」一键切换对比）**：`models/cube_pose_best.pt`（6.4 MB），兼容黑边、无贴纸、GAN 圆形 Logo 与杂乱背景。
  - **Homography 单应性透视矫正**：根据 4 个角点实时通过 `cv2.getPerspectiveTransform` / `cv2.warpPerspective` 拉平为 240×240 正视图再采样，并支持逆投影网格叠加与网页实时预览。
  - **6DoF `solvePnP`（IPPE + LM）+ 实时 3D AR 复原引导**：支持棋盘格相机标定（`scripts/calibrate_camera.py`），实时估计魔方三维姿态 $(R, t)$，通过 `cv2.projectPoints` 直接在真魔方视频表面绘制 3D 线框、坐标轴与动态转动箭头，并支持**闭环视觉检测拧完自动跳下一步**。
  - **Lucas-Kanade 稀疏光流 + `$4^6$` 几何 CSP 自由旋转填表**：光流实时在线对齐朝向，6 面扫齐后由 `$4^6$` 群论约束回溯求解器在 ~15ms 内 100% 唯一锁定 6 面朝向。
  - **无 Logo 白平衡（White-Patch）+ 6×9 匈牙利全局配色优化**：通过 `scipy.optimize.linear_sum_assignment` 严格满足每色 9 格约束，并与物理可解性双路闭环优选。
  - **可复现消融实验与报告图表**：一键运行 `python3 scripts/benchmark_cv_ablation.py` 自动产出对比表与图表至 `reports/`。
- **网页内引导式 6 色校准**：一键按 `C` 依次采样绿/红/蓝/橙/白/黄，自动保存至 `~/.config/qbr/settings.json`，有效解决灯光下橙色与红色混淆问题。
- **Three.js 交互式 3D 魔方（含 Canvas 2D 降级渲染）**：
  - 鼠标拖拽 360° 旋转视角、滚轮缩放、一键切换正面/背面视角。
  - 支持点击 3D 魔方或 2D 展开图手动修色（扫错一两格不用重扫，点一下改色立刻求解）。
  - 支持按钮和键盘（`U / D / L / R / F / B`，加 `Shift` 逆时针）自由转动，以及一键随机打乱体验。
- **双求解引擎（层先法 + Kociemba 最短解）与逐步动画跟拧**：
  - **🎓 层先法（新手七步教学模式，默认）**：按「① 底层十字 → ② 底层角块 → ③ 中层棱块 → ④ 顶层十字 → ⑤ 顶层翻色(小鱼公式) → ⑥ 顶层角块归位 → ⑦ 顶层棱块归位」分阶段展示，支持点击任意阶段直接跳转，并附带每阶段口诀讲解。
  - **⚡ Kociemba 二阶段最短解**：约 20 步极速还原，可与层先法一键无缝切换对比。
  - 支持播放 / 暂停、上一步 / 下一步、点击任意公式步跳转、0.4x–2.5x 倍速调节与中文旋转指引。
- **离线可用 & 零额外 Web 框架依赖**：后端基于 Python 标准库 `ThreadingHTTPServer`，前端本地内嵌 Three.js 与 OrbitControls。

## 快速开始

```bash
git clone git@github.com:Svania-riCw/Cube.git
cd Cube
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt

# 启动端到端网页版（默认打开 http://127.0.0.1:8765）
python3 run_web.py
```

常用启动参数：

```bash
python3 run_web.py --port 8765          # 指定端口
python3 run_web.py --camera 0           # 指定摄像头编号
python3 run_web.py --no-camera          # 不启用摄像头，纯 3D 模拟器模式
python3 run_web.py --no-browser         # 启动服务但不自动弹浏览器
```

## 6 面扫描顺序

打乱的魔方只需看每面正中间的**中心块颜色**：

1. **绿面**：绿色中心块朝向摄像头、白色中心块朝上 → 按 `Space` 录入。
2. **红 / 蓝 / 橙**：始终保持**白心朝上**，水平旋转 90° 依次录入 3 个侧面。
3. **白面**：回到绿心对镜头、白心朝上，向前翻 90°（白心对镜头、绿心朝下）→ 录入。
4. **黄面**：回到绿心对镜头、白心朝上，向后翻 90°（黄心对镜头、绿心朝上）→ 录入。

> **照着 3D 动画复原时**：请将魔方转回**绿色中心块面向自己、白色中心块朝上**（与右侧 3D 魔方正面视角完全一致），再按步骤逐一转动。

## 项目结构

```text
├── run_web.py              # 端到端 Web 版启动入口
├── src/
│   ├── cv_engine.py        # 无头 OpenCV 摄像头扫描、GAN Logo 中心兜底、颜色校准
│   ├── cube_model.py       # 3D 魔方数学模型、状态校验、随机打乱与 Kociemba 求解
│   ├── web_server.py       # 多线程 HTTP 服务（MJPEG 视频流 + JSON REST API）
│   ├── colordetection.py   # CIE Lab / CIEDE2000 颜色匹配
│   ├── helpers.py          # 色彩空间转换与 CIEDE2000 计算
│   ├── config.py           # 本地配置读写（~/.config/qbr/settings.json）
│   └── qbr.py              # 保留的原版 CLI 入口
└── web/
    ├── index.html          # 单页应用主界面
    ├── style.css           # 深色工作台样式
    ├── cube3d.js           # Three.js 3D 魔方渲染、动画与 Canvas 2D 降级兼容
    ├── app.js              # 扫描、校准、修色、求解与播放器交互逻辑
    └── vendor/             # 本地内嵌 Three.js 与 OrbitControls
```

## License

MIT License (based on [kkoomen/qbr](https://github.com/kkoomen/qbr)).
