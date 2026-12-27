# 方寸世界构建与检查

在仓库根目录操作。演示命令和场景说明见 [交付说明](../demo/CUBE.md)。构建依赖当前工作区已有的 web、journey、postmark、heritage 和 demo/Heritage_3D 素材。发布包可单独演示，重新构建则使用本仓库。

```bash
npm ci --prefix continuum
node continuum/build.mjs
node continuum/test.mjs
node continuum/validate.mjs
```

原服务测试需先运行 `./run_cube.sh --no-browser`，再运行 `ENGINE=http://127.0.0.1:8765/cube node continuum/test.mjs`。可用 CUBE_CHROME 指定 Chromium 路径。测试用图在 datasets/cube_pose/images/val。

`embed.mjs` 从原 web/index.html 和 web/app.js 编译同源识别工作台，追加 scanner.js 适配器。修改原网页后需重新构建。四套高度图已缓存，重新生成需要已有的深度模型及其环境，运行 `python continuum/prepare.py`。

短片渲染与打包使用项目已有音轨和本地许可文件。渲染文件缓存在 /tmp/cubepass/frames，变更镜头后用新的 OUT 目录。

```bash
mkdir -p /tmp/cubepass
node continuum/build.mjs film
bash continuum/film.sh
bash continuum/encode.sh
python continuum/package.py
```
