# 方寸浮城开发说明

作品与操作说明见 [交付说明](../demo/Worlds_README.md)。新作保留 `web/`、`src/` 和旧版浮雕展映文件的原有行为。以下命令都从 Cube_3D 根目录执行。

## 重建与盲拼

1. `reconstruct.py` 先从绘制的立面曲线生成六类部件各 16 个方位的正投影二值轮廓，再由 PyTorch 计算轮廓条带的交集，逐层估算径向边界、化简轮廓并导出多边形环。每个模板使用给定的边数。各自的输入视角重投影 IoU 保存在 `data/hulls.json`，范围 0.995945 至 0.999021。这个指标衡量对设计轮廓的拟合程度。
2. `worlds.js` 布置地貌、主体和细节。`solid.js` 按格线切割凸体，排序截面顶点并封口，再合批成 54 份局部三角网格。沿切口保留窄缝。六面共 3,818 个建模部件，其中 616 个跨格。九格在渲染时分别挂到所属小块，转层时沿轴向先移出再旋转。
3. `solve.py` 使用已有微调权重 `models/picture_dino.pt`、中心校正模型和 LI-MGC。每幅正投影为 1152 × 1152，切成 384 像素方块，输入求解器前缩至 96 像素。预制几何与盲拼使用同一场景坐标。新版本没有重新训练图生三维模型。此次在 Yingxy 的 NVIDIA A100-SXM4-80GB 上执行了轮廓重建和 DINOv2 盲拼推断。
4. `data/trials.json` 保留种子、全部案例、预测的块编号和旋转、求解步骤及耗时。求解后逐像素核对完整拼图，并验证解法可还原真实状态。浏览器端单独逐块核对打乱状态，验证每组解法最终使 27 块的位姿回到初始值。成片第 1 组的解法为 `F2 U L' U2 D' F2 B' U'`。

## 复现

本项目已有的 Python 图案求解环境需要能访问 `.cube-local/dino` 和 `models/`。在 GPU 工作节点运行，或给重建脚本加 `--device cpu`。网页依赖见 `package.json`。准备 Chromium 路径和支持 libx264 的 FFmpeg。

```bash
npm install --prefix diorama
export CUBE_CHROME="$PWD/.cube-local/browser/chromium"
export PYTHONPATH="$PWD/.cube-local/packages:$PWD/src"
python diorama/reconstruct.py diorama/data
MODE=maps node diorama/build.mjs
MODE=maps node diorama/render.mjs
python diorama/solve.py diorama/data/trials.json --seed 1062 --count 12
node diorama/build.mjs
node diorama/check.mjs
MODE=bounds node diorama/render.mjs
MODE=glb node diorama/render.mjs
node diorama/validate.mjs
export DIR="$(mktemp -d)"
MODE=film WIDTH=1920 node diorama/render.mjs
bash diorama/encode.sh
```

仓库已有绘图输入和实测记录，仅重新打包 HTML 可直接执行 `node diorama/build.mjs`。重新做盲拼测试时，可用其他 seed 和独立的输出路径。渲染器支持通过 JOBS 和 RANK 分工，共享同一空目录，每个进程负责不同帧。页面内置短片的转动时长按第一个案例编排。
