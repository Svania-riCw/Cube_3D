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

短片使用项目已有音轨。山景、水面和天光由 mirror/horizon.js 逐帧绘制，中文片名使用 Noto Serif CJK SC。高清帧缓存在 $MIRROR_WORK/frames。中断后可以在同一个目录继续运行 film.sh，重新构建 film.html 会让旧帧失效。发布在线版需要将 CUBE.mp4、CUBE.webm 与 CUBE_Live.html 放在 demo 下。更新视频后重新构建在线和离线两版网页，直接使用 demo 目录中的文件。最后一条命令检查模型清单、在线视频版本和离线页内嵌的 WebM，默认不生成压缩包。

```bash
export MIRROR_WORK="$(mktemp -d /tmp/cube-film.XXXXXXXX)"
node continuum/build.mjs film
bash continuum/film.sh
bash continuum/encode.sh
node continuum/build.mjs service
node continuum/build.mjs
python continuum/package.py
```

上海场景使用 [OpenStreetMap](https://www.openstreetmap.org/copyright) 的建筑轮廓与道路。按 `continuum/atlas/shanghai.py` 中的 BOUNDS 从 OSM Map API 下载四份 XML，命名为 `st-campus.osm`、`st-pudong.osm`、`st-palace.osm`、`st-bund.osm`。安装 numpy、Pillow、shapely 和 mapbox-earcut 后，从仓库根目录生成七个场景、图鉴预览并验证切片。

```bash
python continuum/atlas/shanghai.py /tmp
node continuum/build.mjs film
node continuum/atlas/shots.mjs
node continuum/survey/check.mjs
```
