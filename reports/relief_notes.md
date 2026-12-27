# 图案魔方的复原验证

用模型给出的全部转动操作实际作用于打乱后的仿真状态。只有 54 枚贴纸的编号和朝向全部归位才计为成功。可执行但复原图案错误的操作序列计为失败。所有方案在一轮中使用同样的碎片。下列结果只覆盖仿真，不能外推到真实相机扫描。

## 独立验证

锁定第 5 版后，取与开发集文件名无交集的 288 张 Oxford Flowers 102 图像，组成 48 套六面图案。每套随机打乱 20 步。每张贴纸在 96 像素边长的条件下裁去每侧 6 像素，再对各观测面施加不同亮度与色调扰动。测试不需要已知原图或打乱历史。独立验证与花卉开发集来自同一图像库。

| 方法 | 完整复原 | 位置、方向均正确的贴纸 |
|---|---:|---:|
| LI-MGC | 42 / 48 | 2583 / 2592 |
| LI-MGC + ConvNeXt | 42 / 48 | 2583 / 2592 |
| DINOv2 + 块关系 + 曝光校正 + 中心复核 | **46 / 48** | **2589 / 2592** |

两套失败案例为零基编号 34 和 39，分别有两枚和一枚中心贴纸朝向错误。原始汇总见 [relief_holdout.json](relief_holdout.json)。测试规模较小，未做显著性声明。

## 开发过程

| 版本 | 变化 | 内置三套图案 | 24 套混合照片 | 48 套花卉开发集 |
|---|---|---:|---:|---:|
| [1](relief_v1.json) | DINOv2-S 最后两层及物理块关系头，8 轮 | 56/60 | — | — |
| [2](relief_v2.json) | 32 轮、调整接缝权重、提前修正棱块奇偶性 | 60/60 | 21/24 | — |
| [3](relief_v3.json) | 整面复核中心的 180° 朝向 | 60/60 | 24/24 | 44/48 |
| [4](relief_v4.json) | 从推断的相邻关系恢复各观测面的曝光，再拼一次 | 60/60 | 24/24 | 46/48 |
| [5](relief_v5.json) | 四种朝向打分，联合求解六面中心的合法旋转组合 | 60/60 | 24/24 | 47/48 |

内置三套图案各重复 10 次理想条件及 10 次带黑缝和光照扰动的打乱，合计 60 次。它们只涉及 18 幅原画。混合照片取自本地原有 data/picture_cube_train 文件夹。该目录是旧接缝模型的训练素材，表中三个对比方案均不调用该旧接缝模型。开发集用于调整方案，仅独立验证用于汇报最终比较。

## 训练与复验

使用 8 张 A100 80GB 对 DINOv2-S/14 的最后两个编码层、图关系与边界匹配头进行微调，再训练 ResNet18 中心朝向评分器。训练数据为 [Imagenette 320](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) 的 9,469 张训练图，验证目录含 3,925 张图。整魔方批次按 6 张图组合，余数丢弃，多卡采样器会补齐尾批。最佳接缝首选命中率 47.765%，衡量单边匹配，与整颗魔方复原率是两个指标。深度使用预训练 Depth Anything V2 Small，未微调深度模型。DINOv2-S 基础权重和深度权重在 .cube-local 中缓存。

```sh
export TORCH_HOME="$PWD/.cube-local/torch"
torchrun --standalone --nproc_per_node=8 scripts/train_picture_encoder.py --data .cube-local/raw/imagenette2-320 --batch 5 --epochs 32 --output models/picture_dino.pt
torchrun --standalone --nproc_per_node=8 scripts/train_picture_center.py --data .cube-local/raw/imagenette2-320 --epochs 24 --output models/picture_center.pt
python scripts/benchmark_relief.py results.json
python scripts/benchmark_relief.py holdout.json --holdout
```

花卉测试使用 [Flowers 102 原始图像包](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz) 在归档顺序下的前两组各 288 张 JPG，分别放入 .cube-local/flowers 与 .cube-local/flowers_holdout。对应文件名和训练记录保存在本目录。实际求解采用已有的离散转动约束，未对渲染结果进行视觉补画。三档浮雕使用统一高度场、顶点网格和基于图案亮度的微表面凹凸与粗糙度，未生成封闭的自由视角场景模型。
