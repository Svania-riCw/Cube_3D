# 方寸世界 · 工程复验

展映入口和使用说明在 [demo/World_in_a_Cube.md](../demo/World_in_a_Cube.md)。新作品沿用现有项目的静态资源、既有微调权重与多视图重建。以下命令从项目根目录运行，脚本写入同名展映文件。旧版各自的入口不变。

## 构建和测试

使用 Node 22 和项目已准备好的 journey/data，在项目根目录执行以下命令。浏览器默认为 .cube-local/browser/chromium，也可通过 CUBE_CHROME 指定其他 Chromium 可执行文件。

```sh
npm ci --prefix journey
node journey/build.mjs
node journey/test.mjs
node journey/scan-test.mjs
node journey/live-test.mjs
node journey/glb-test.mjs
```

- build.mjs 将两套界面、两种识别模型、音频、图片、地图与六份 GLB 打包到同一个本地 HTML。浏览器中的 ONNX Runtime Web 使用单线程 WASM，模型与运行库通过 Blob 载入。地图页与主页面共享六个模型。单机文件使用经典 Worker 执行独立盲拼与两阶段求解。
- test.mjs 验证入口、音轨时间、八步盲拼、预设回放、照片识别、地图选择、信笺下载和自选结局。截图写到 /tmp/fc。scan-test.mjs 生成六张对齐手动框的合成色面，核对采色、可解性和步骤。live-test.mjs 以浏览器画布视频流替代摄像头，检测遮挡丢失与关闭。glb-test.mjs 下载八种完整魔方并检查结构和格式，同时更新主 GLB。预览图为展映页面截图。
- solver.js 仅接收按当前槽位排列的四边 RGB 或六面颜色字符串。observe.js 在主线程生成输入。搜索双向各四层，位置与朝向的独立验算由主场景完成。真实模型和微缩场景的 A100 记录来自 audit_gpu.py，算法入口为 src/picture_cube_solver.py。
- qa.json 保存交付时的检查结果。测试图像在项目验证集内，不能当作实拍跟踪性能统计。打包程序还读取项目本机 ONNX Runtime 与 Ultralytics 的许可文件。

## 短片

```sh
node journey/build.mjs film
export OUT=/tmp/fc/new-frames
bash journey/film.sh
bash journey/encode.sh
python journey/package.py
```

film.js 按绝对时间绘制 90 秒，分帧采用 24 fps。OUT 需指定新的或同版本的帧目录，渲染会跳过已有文件。JOBS 默认 4。FFMPEG 可指定已安装的 ffmpeg。配乐文件仅用于作品内嵌。默认影片使用预设旅程，自选路线在浏览器中动态渲染。

## 重建资源

prepare.py 从 supercube_model 和现有古桥重建缓存生成刚体规则、原始视角抽样和穿桥网格，并检测摄影机线段。convert.py 导出两套已训练 YOLO 角点模型。audit_gpu.py 的参数为结果 JSON 路径，需要在已有图案盲拼 Python 环境和获分配的 CUDA 设备中运行。日常网页构建与离线体验无需重新训练或重跑这些脚本。
