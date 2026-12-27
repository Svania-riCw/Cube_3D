# 山海六景 · 浮雕魔方

直接双击 **Cube_3D_Shanhai.mp4** 查看 31 秒静音演示。双击 **Cube_3D_Shanhai.html** 可以断网回放、暂停和选择章节。交互回放需要支持 WebGL 2 的现代浏览器。展映记录一例实际的十步打乱和复原，二维分解与折叠是可视化讲解。最后十步逐层转动使用求解器返回的真实序列。

## 现场盲拼

在项目根目录运行 `./run_art.sh`，访问 [图案盲拼](http://127.0.0.1:8765/?art=1)。可选浮世绘、名画和摄影，选择打乱后点击「无原图盲拼求解」。点击下面的六面缩略图查看大图，拖动魔方、切换高度或逐步播放。在共享文件系统上，首次启动时请留意终端的 `Art models ready`。离线展映不依赖 Python。

模型接收按打乱后固定槽位排列的 54 枚碎片。每个小块的位置关系已知，原图、打乱历史和标准答案不参与求解。每面图在整面估计深度后才切成九块。毫米值按 57 mm 魔方换算，表示数字浮雕高度上限。相机直接拍摄任意图案魔方并自动提取碎片尚未接入此模式。

## 运行环境与复验

本机已有依赖与权重。迁移时保留 `models/picture_dino.pt`、`models/picture_center.pt`、`web/assets/picture_cube/` 和项目源码。可在 Python 3.10 环境安装 `requirements-art.txt`，再运行 `python scripts/fetch_art_models.py`。启动脚本可用 `CUBE_PYTHON` 指定解释器。运行普通版时仍可使用 `python run_web.py`。

- `python scripts/verify_art.py --predict` 复核展映案例、中心旋转约束、复原步骤、高清图与高度图。
- `python scripts/bake_picture_depth.py` 预计算三套原图的整面高度场。缓存以重建图像内容为键，仅在求解完成后使用。新图案或光照扰动会触发在线估深。
- `python scripts/benchmark_relief.py results.json` 在相同观测上比较各算法。加 `--holdout` 则只运行独立的 48 套花卉测试。结果与数据口径见 [评测记录](../reports/relief_notes.md)。
- 从根目录运行 `npm install --no-save esbuild playwright` 后，`node scripts/package_gallery.mjs` 可重新打包单文件。使用已安装的 Chromium 并通过环境变量 `CUBE_CHROME` 指定程序路径，启动服务后运行 `node scripts/export_gallery.mjs` 导出逐帧 JPEG，再用下面的命令编码。

```sh
ffmpeg -framerate 24 -i frames/%04d.jpg -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -crf 16 -movflags +faststart demo/Cube_3D_Shanhai.mp4
```

版画来自芝加哥艺术博物馆公开馆藏。六件作品的标题、来源和公有领域标记见 [sources.json](../web/assets/picture_cube/edo/sources.json)。展映所用的推理数据见 [result.json](../web/assets/picture_cube/exhibit/result.json)。
