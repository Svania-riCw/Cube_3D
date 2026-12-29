# 54 格空间记忆的仿真训练

本轮目标是从同一个打乱状态的多段整颗翻转视频恢复标准 URFDLB 顺序的 54 格颜色。全程使用仿真数据，训练和评测不涉及实体录像。每段 31 帧，包含 16 个关键姿态和 15 个过渡帧。每次运动为静止或绕一个轴的四分之一圈，叠加相机抖动、运动模糊、曝光变化和手部遮挡。片段之间从不同朝向开始。关键帧节奏已知，段内姿态估计使用整段上下文。

## 空间记忆如何更新

1. [生成观测](../../../scripts/spatial_memory_data.py)时，冻结 Qwen3-VL 视觉编码器、上一轮的 ViewTransformer、VideoPose 和 ViewTrack。输入视频像素，预测每帧的姿态、转动、可见性和角点。每个关键视图连同相邻的过渡视图，对九格各采 5×5 个 RGB 点。
2. [记忆网络](../../../scripts/train_spatial_memory.py)利用图像特征、颜色一致性和可见性预测写入权重，融合两套姿态分数和中心色证据，沿着刚体允许的路径解码。24 种姿态各对应 9 个固定的三维格子地址，216 个映射已用三维基向量逐一核对。每格存 64 维特征和 6 类颜色概率的加权和，以及累计权重。后续观察可以跨片段更新同一份状态。
3. 第一版独立读取每格。第二版加入棱块、角块伙伴、同面上下文和 54 格自注意力。训练监督来自模拟器的真实颜色与姿态。训练损失为已写入位置的状态交叉熵加 0.65 倍按可见性加权的局部读色交叉熵。第二版每 4 个关键视图监督一次。模型按验证集 54 格全对数选择，同分时比较已写入格的准确率。
4. [复原评测](../../../scripts/eval_spatial_memory.py)要求 54 个位置都有观测，结合已有的物理约束解码器检查候选间距和修正代价。每次接受候选后核对隐藏的原始状态并在其上回放解法。评测记录首次接受的结果，误判后即使补看会恢复也计入误判。

## 训练和单段评测

8 张 A100 80 GB，4 个训练分片分别拆给两张卡。合计 18,432 颗魔方，每颗一条轨迹，共 571,392 帧。随机翻转和模拟操作者优先展示少见面的轨迹各占一半，按批交替生成。两版共享冻结特征。训练时 GPU0–7 均参与数据并行。

| 版本 | 可训练参数 | 全局批量 | 步数 | 选用步数 | 优先展示少见面，直接 54 格全对 | 随机翻转，直接 54 格全对 |
|---|---:|---:|---:|---:|---:|---:|
| [第一版](base.json) | 33,845 | 768 | 2,000 | 1,600 | 257/1,024 | 87/1,024 |
| [第二版](structured.json) | 114,107 | 1,280 | 1,800 | 1,400 | 940/1,024 | 358/1,024 |

上述两组各由原有 256 颗测试魔方生成 4 条轨迹。同一套测试用于两版比较。随机翻转中，414/1,024 段真正展示了六个正面，第二版在这 414 段中直接读对 358 段。真实姿态只用于对照实验中的写入地址，角点和可见性仍由预测得到。

| 第二版姿态来源 | 优先展示少见面，展示六面共 1,022 段 | 随机翻转，展示六面共 414 段 |
|---|---:|---:|
| Qwen 视觉特征与时序模型，刚体路径解码 | 833 | 308 |
| 加入 VideoPose 和中心色证据 | 940 | 358 |
| 真实写入姿态 | 977 | 379 |

表中为已覆盖六面的片段中直接 54 格全对的数量。单段指标未经过魔方物理状态投影。[第一版跨段复测](base_replay.json)与第二版新增的 512 局使用不同样本。

## 新增 512 局仿真验收

使用种子 99000000 至 99000511 构造另一批打乱和纹理，分别渲染随机、优先展示少见面的两套序列，每局每种方式最多四段。选定第二版权重后进行评测。优先展示由模拟操作者按真实面出现次数采样，模型没有获得这些次数。表中策略共用同一批魔方，独立记忆策略是在检查累计确认的误判之后追加的诊断。

| 翻转和接受策略 | 最多关键视角 | 正确复原 | 误判 | 需补看 |
|---|---:|---:|---:|---:|
| 完全随机，首次接受 | 16 | 188 | 1 | 323 |
| 完全随机，首次接受 | 32 | 454 | 2 | 56 |
| 完全随机，首次接受 | 48 | 494 | 3 | 15 |
| 完全随机，首次接受 | 64 | 505 | 3 | 4 |
| 完全随机，累计状态连续两次相同 | 64 | 494 | 2 | 16 |
| 完全随机，两份独立记忆一致 | 64 | 376 | 1 | 135 |
| 前两段随机，后两段优先展示少见面，两份独立记忆一致 | 64 | 498 | 0 | 14 |
| 每段优先展示少见面，两份独立记忆一致 | 64 | 505 | 0 | 7 |

[单份记忆](fresh.json)下，完全随机累计四段后直接 54 格全对为 476/512。表中首次接受策略通过物理约束、求解和回放后得出结果。[独立记忆](independent.json)将第 1、3 段写入一份状态，第 2、4 段写入另一份，两者均通过物理校验且给出同一状态才接受。两份记忆共享模型和魔方外观，观测片段互不重叠。

## 复现

使用项目原有 Qwen 环境，在同一台 8 卡节点运行。DATA 指向包含 train0 至 train3、val 和 test 的 96 像素图集及对应标签的目录，CACHE 是节点本地临时目录，OUT 是训练输出根目录。脚本用 torchrun 的单机 8 个进程，特征与评测缓存按进程编号划分。

```bash
export PYTHONPATH=src:.cube-local/cv3/lib:.cube-local/packages
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nproc-per-node=8 scripts/spatial_memory_data.py .cube-local/cv3/qwen models/cube_vlm "$DATA" "$CACHE"
torchrun --standalone --nproc-per-node=8 scripts/train_spatial_memory.py "$CACHE" "$OUT/memory54" --steps 2000 --batch 96
torchrun --standalone --nproc-per-node=8 scripts/eval_spatial_memory.py "$CACHE" "$OUT/memory54"
torchrun --standalone --nproc-per-node=8 scripts/spatial_memory_data.py .cube-local/cv3/qwen models/cube_vlm "$DATA" "$CACHE" --fresh --batch 32
torchrun --standalone --nproc-per-node=8 scripts/train_spatial_memory.py "$CACHE" "$OUT/structure54" --initial "$OUT/memory54/memory54.pt" --steps 1800 --batch 160
torchrun --standalone --nproc-per-node=8 scripts/eval_spatial_memory.py "$CACHE" "$OUT/structure54" --fresh
torchrun --standalone --nproc-per-node=8 scripts/eval_spatial_memory.py "$CACHE" "$OUT/structure54" --fresh --independent
```

[第一版参数](../../../models/cube_vlm/spatial54/base.pt)与[第二版参数](../../../models/cube_vlm/spatial54/structured.pt)分别对应两个训练目录内的 memory54.pt。第二版使用 CubeMemory(structured=True)。调用 scan 时可传入上一段返回的状态，换打乱局时清空状态。当前实验使用按节奏切分的仿真片段，实时采集页还在使用原先的手持定位与同面复核流程。
