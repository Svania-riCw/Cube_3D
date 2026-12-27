# 世界遗迹 · 多视图重建与图案盲拼

直接体验请看 [成品说明](../demo/Heritage_README.md)。主包是 [Heritage_Package.zip](../demo/Heritage_Package.zip)，全分辨率融合点云另存为 [Heritage_Clouds.zip](../demo/Heritage_Clouds.zip)。山海六景和微缩建筑版沿用原文件。

## 数据与运行环境

所有命令均在 Cube_3D 根目录执行。当前工作区已有完整素材，可以直接进行验证。原始图像与相机来自 [FUNES.WORLD Open 3D Architecture Dataset](https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/tree/main/pinhole_1600)，署名与非商业许可见成品说明。没有导入现成建筑网格。

| 位置 | 内容 |
|---|---|
| .cube-local/heritage/raw | 按场景命名的去畸变照片 ZIP、标定相机、训练与测试划分 |
| .cube-local/heritage/clouds | 每处的 fused.ply、selected.json、meta.json |
| .cube-local/heritage/baked | 定稿时的裁切点、修补网格、UV、纹理、正射图和切块缓存 |
| heritage/data | 制作网页所需的点云抽样、图像、16 组求解结果、评估与相机记录 |
| demo/Heritage_3D | 6 个单体与 1 个整方模型，均为嵌入式 glTF 2.0 |
| demo/Heritage_Evidence | 同一留出视角的实拍照片和网格重投影 |

工作区使用 Python 3.10。CPU 几何处理依赖见 heritage/requirements.txt，纹理烘焙需 C++17 编译器。GPU 稠密重建需 pycolmap-cuda12==4.2.1 和可用的 CUDA 12 运行时。盲拼使用仓库的 requirements-art.txt、.cube-local/dino 和 models/picture_dino.pt。推荐为重建与盲拼分别准备环境。网页构建使用 Node.js、heritage/package.json 与仓库本地的 Three.js。

## 直接复核现有成品

```bash
python heritage/verify.py
npm install --prefix heritage
node heritage/validate.mjs
export CUBE_CHROME="$PWD/.cube-local/browser/chromium"
node heritage/check.mjs
```

verify.py 从交付的 GLB 读取索引与坐标，跨 UV 接缝按精确位置焊接。检查 54 块的边封闭、绕向、体积，比较单体和整方切片，验证 27 个父节点的位置与朝向，并比对 HTML 内嵌数据。重算 16 次打乱、预测状态与转层过程，检查高清图逐像素一致。validate.mjs 用 Khronos glTF Validator 检查 7 个文件。check.mjs 通过本地 file URL 测试离线加载、单体切换、拆分、点云、手动转层、回放、短片控制和手机模拟缩放。

## 从照片重新制作

重建命令会更新同名产物。保留定稿时可先复制项目，并将 ARCHIVE_DIR 与 CLOUD_ROOT 分别指向新的素材和点云目录。

```bash
bash heritage/rebuild.sh fetch
# 在已分配的 CUDA 节点中运行。可通过 GPUS 指定可见设备序号。
GPUS=0,1,2,3,4,5,6,7 bash heritage/rebuild.sh stereo
# 切换到 CPU 几何环境。已有定稿点云时可以从此处开始。
bash heritage/rebuild.sh mesh
# 切换到盲拼环境，使用现有的图案边界匹配权重。
python heritage/solve.py heritage/data/trials.json --seed 2711 --count 16
```

fetch 会按 Hugging Face LFS 元数据核对归档。stereo 根据各场景的 *_views.json 重放原始相机选择，仅接收注册的训练视角，按场景采用 1104 至 1152 像素长边，9 邻视角、3 轮迭代、几何一致性检查和深度融合。完整配置在各场景 JSON 内。GPU 计算和多线程网格简化存在数值差异，重跑后应重新验收。

mesh 先按 sites.json 对齐局部坐标并去除孤立匹配，再用 Open3D Poisson 重建、简化与 MeshFix 修补。清真寺塔顶用实测截面中位数约束形状，酒店移除邻近街区并补上河岸底座。xatlas 展开 UV，bake.cpp 通过逐视角深度缓冲判断可见性。preview.py 渲染俯视图。cut.py 用 Manifold 布尔相交生成九格，以原三角形重心坐标传递 UV，检查切割前后的体积守恒，最后在平面方向缩至 99.1% 留出格缝。assets.py 导出可独立移动的节点。

盲拼算法先从正射图块推断格位与朝向，三维展示再读取对应几何。六个面按 URFDLB 排列，依次为 yuh、seli、cend、fulle、det、sri。三维重建在素材制作阶段完成，离线网页无需 GPU 推理服务。本次没有新增模型训练。留出图片仅用于 holdout.py 比较，原始位姿由数据提供方标定。

## 重新导出

```bash
node heritage/build.mjs
python heritage/verify.py
node heritage/validate.mjs
node heritage/check.mjs
# 使用新的空目录，渲染器会复用目录中已有的帧。
export DIR="$(mktemp -d)"
export FFMPEG="$PWD/$(echo .cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-*)"
JOBS=4 bash heritage/film.sh
cp "$DIR/0048.jpg" demo/Cube_3D_Heritage.jpg
"$FFMPEG" -hide_banner -xerror -i demo/Cube_3D_Heritage.mp4 -f null -
python heritage/package.py
python heritage/export_clouds.py
```

需要浏览器能使用 WebGL 2、中文字体及带 libx264 的 FFmpeg。可将 CUBE_CHROME 与 FFMPEG 改为本机可执行文件路径。成片为 1128 帧。两份 ZIP 分别写入临时文件，完整解压校验成功后再替换目标。

## 独立激光参考

[ETH3D Courtyard](https://www.eth3d.net/datasets) 的 38 个视角使用 1280 像素长边、8 个样本。以官方 scan_alignment.mlp 提供的变换，在两份激光扫描中取最近点，不做后验配准。1,529,460 个融合点到最近激光点的单向距离中位数 10.63 毫米，90 分位 98.00 毫米，20 毫米内占 68.3%。该抽查不测完整性，不能外推为六处建筑的测量精度。

```bash
ARCHIVE_DIR="$PWD/.cube-local/heritage" python heritage/accuracy.py
```
