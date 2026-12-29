# 方寸世界构建与检查

在仓库根目录操作。演示命令和场景说明见 [交付说明](../demo/CUBE.md)。构建依赖当前工作区已有的 web、journey、postmark、heritage 和 demo/Heritage_3D 素材。demo/CUBE.html 可单独演示，重新构建则使用本仓库。

```bash
npm ci --prefix continuum
node continuum/build.mjs
node continuum/test.mjs
node continuum/validate.mjs
```

原服务测试需先运行 `./run_cube.sh --no-browser`，再运行 `ENGINE=http://127.0.0.1:8765/cube node continuum/test.mjs`。可用 CUBE_CHROME 指定 Chromium 路径。测试用图在 datasets/cube_pose/images/val。

`embed.mjs` 从原 web/index.html 和 web/app.js 编译同源识别工作台，追加 scanner.js 适配器。修改原网页后需重新构建。四套高度图已缓存，重新生成需要已有的深度模型及其环境，运行 `python continuum/prepare.py`。

## 102 秒主片

镜头时间表和评分口径见 [demo/CUBE.md](../demo/CUBE.md)。当前成片从 `launch/` 构建，`mirror/` 保留旧版古桥镜头及共享实验代码。图案盲拼用棱块、角块交替匹配和跨面曝光校正，求解时检查中心朝向的奇偶约束。成片中的图案、几何与实拍案例均须通过复原回放。镜头中的金色天光和线框是渲染效果，几何来自项目重建的塞利米耶清真寺。交互第 05 章仍可穿行古桥。

重新制作需要工作区内的相机原片、已裁剪的实拍序列和推理轨迹、FUNES 原始航拍包、重建的纹理及 UV 数据。准备 Python 环境中的 OpenCV、Pillow、NumPy 和 ONNX Runtime，浏览器需要 Noto Sans CJK SC 及 Liberation Sans。全片共 2448 帧，102 秒。英文旁白和原创配乐由 Sound 分轨生成。保留的录音在私有工作区 .cube-local/vlm-exhibit/english/audio。下面命令在独立目录生成候选成片，不会覆盖演示文件。

```bash
export MIRROR_WORK="$(mktemp -d /tmp/cube-film.XXXXXXXX)"
mkdir -p "$MIRROR_WORK/audio"
cp .cube-local/vlm-exhibit/english/audio/{music,vo0,vo1,vo2b,vo3,vo4}.wav "$MIRROR_WORK/audio/"
export PYTHONPATH="src:scripts:$PYTHONPATH"
python continuum/launch/photo.py
python continuum/launch/replay.py
python continuum/launch/spires.py
python continuum/launch/camera.py .cube-local/cv3/live/*-17-spin.webm
python continuum/launch/mix.py
python continuum/launch/captions.py
CASES=10 STRICT=1 node continuum/launch/test_light.mjs
node continuum/launch/build.mjs
node continuum/launch/render.mjs
python continuum/launch/guide.py
bash continuum/launch/encode.sh mp4
bash continuum/launch/encode.sh webm
```

可以用 `TIMES=7,15,22,63,67,74` 指定抽帧。并行渲染时设置相同的 `JOBS` 和各自从零开始的 `RANK`。核对画面后将主片、单独片段、预览图、CUBE.en.srt 和 CUBE_CV_Guide.html 替换到 demo 下，再运行以下检查。最后一条命令确认服务版本及离线内嵌 WebM 一致。

```bash
node continuum/build.mjs service
node --max-old-space-size=5200 continuum/build.mjs
python continuum/package.py
```

上海场景使用 [OpenStreetMap](https://www.openstreetmap.org/copyright) 的建筑轮廓与道路。按 `continuum/atlas/shanghai.py` 中的 BOUNDS 从 OSM Map API 下载四份 XML，命名为 `st-campus.osm`、`st-pudong.osm`、`st-palace.osm`、`st-bund.osm`。安装 numpy、Pillow、shapely 和 mapbox-earcut 后，从仓库根目录生成七个场景、图鉴预览并验证切片。

```bash
python continuum/atlas/shanghai.py /tmp
node continuum/build.mjs film
node continuum/atlas/shots.mjs
node continuum/survey/check.mjs
```


## VLM 空间记忆

`vlm_replay.json` 由 `scripts/export_vlm_replay.py --start 731000002` 在项目的 Qwen 环境中导出。包含两段各 76 帧的仿真观测和 32 个关键视角的空间记忆读出。窗口内使用双向上下文，输入不给打乱真值。脚本检查末次写入和常规推理一致，再核验隐藏状态及解法。该例按首轮缺面、二轮通过筛选，供讲解使用。

`scripts/run_vlm_exhibit.sh` 启动仅在回环地址监听的模型版服务。依赖本地 Qwen 基座、空间记忆权重、ONNX 定位器和项目 Python 环境。项目页试拍与原来的盲测录制台分开，按临时会话在内存中推理。第 02 章可接收核验后的复原步骤。普通启动与离线文件不依赖 Qwen。

主片第 6 秒展示 YOLO 实拍，第 13 秒展示 VLM 独立识别。第 20 秒的精选实拍图采用 `reports/cube_vlm/spatial54/token_memory/showcase.json` 中的展示编号与原始局号映射。独立盲测不能用这组精选样例代替。可用 `node continuum/test_vlm.mjs` 检查离线版，用 `CUBE_URL=http://127.0.0.1:8876/cube node continuum/test_vlm.mjs` 检查在线版。指定 `CAMERA_FIXTURE` 为受控 Y4M 文件可测试摄像头，指定 `REFERENCE` 比对预期状态。

## 自由翻转与深度模型

首页「自由翻转仿真」由 `spin.js` 读取 `spin_replay.json`，展示四角检测、逐格读色及方向校正。由 `scripts/export_spin_replay.py` 导出变速第 0 局的 192 帧及 22 个关键帧。第 02 章「实拍双片复原」读取 `real_case.json`，只含两次识别一致的状态、16 步解法及统计。浏览器在转入第 02 章前以独立的转层实现核验状态和解法。[模型和评测记录](../reports/cube_vlm/README.md) 中含训练入口。

第四章默认加载 TinyDepthNet v3 蒸馏版。自训版以随机初始化的 192×192 残差网络学习渲染高程、传感器相对深度、梯度和法向。蒸馏版追加 Imagenette 训练集与 DA2-S 伪标签。两套模型均以 ONNX 导出，网页使用 `depth/` 中四个主题各六面的预计算深度。短片以 `launch/spires.py` 重新计算六张尖塔照片的蒸馏深度。导出顺序为 bridge、edo、art、photo，每组按 URFDLB 排列。v2 和传统 CV 仍支持浏览器计算。

[逐项结果](depth/metrics.json) 记录了 27 处留出建筑的 270 张渲染视图、24 张展图和 ONNX 对齐误差。两项数据里的深度参照分别是渲染深度和 DA2 输出。v3 使用了已有的全部 1,800 个传感器样本，没有用它们报告泛化精度。复现时将 `DEPTH_RUN` 指向独立目录，将 `IMAGENETTE` 指向含 train 子目录的数据根路径，教师权重位于 `.cube-local/depth`。

```bash
export PYTHONHASHSEED=42
python scripts/prepare_depth_v3.py "$DEPTH_RUN"
python scripts/prepare_depth_v3.py "$DEPTH_RUN" --images "$IMAGENETTE"
python scripts/train_depth_v3.py "$DEPTH_RUN" --epochs 16
python scripts/train_depth_v3.py "$DEPTH_RUN" --epochs 10 --distill
python scripts/eval_depth_v3.py "$DEPTH_RUN"
node continuum/build.mjs service
```


## 展映与讲义

电影版使用 cinema.css 和 scan-cinema.css，像素版保留原样式。使用 ?theme=pixel 或 ?theme=cinema 指定打开时的样式。按钮在运行时切换并保存浏览器偏好。build.mjs 将 demo/CUBE_CV_Guide.html 内嵌到两个版本，讲义本身也能单独打开。
实拍 03 的 replay.py 依赖实拍 17 的 real、alt 缓存特征、训练头与旧参考轨迹。取原录像 0 秒开始，按本片手工入镜时间 0.60 秒放行观测，首次确认后才比较参考。未改动选集或模型评测。字幕已烧入主片 WebM、MP4 与短片，另交付整片 SRT。FFmpeg 需要 libass 和可用的 Liberation Sans，缺少系统字体配置时可设置 FONTCONFIG_FILE 指向包含该字体的配置。
