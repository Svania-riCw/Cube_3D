# 变速翻转下的朝向校正和主动补看

[上一轮](README.md)的 512 局随机翻转中，3 次误判都出现了同一面内的朝向错误。把写入地址换成真实姿态后，2 次能正确通过。4 局未完成中有 2 局从未展示某个正面。[逐局记录](errors.json)由[复查脚本](../../../scripts/diagnose_spatial_memory.py)产生。

## 训练与原样本复测

冻结 Qwen3-VL、时序模型和 54 格记忆，使用 18,432 条缓存轨迹训练[朝向校正网络](../../../scripts/train_spatial_alignment.py)。当前视角与其他视角的九格颜色进行对比时，先从记忆里去掉它自己的投票。网络结合匹配度、中心色、姿态和转动分数，调整 24 种朝向的分数。训练对真实朝向的边缘概率取负对数，推理时按合法转动路径解码，低置信度的视角降低写入权重。

8 张 A100 数据并行，全局批量 1,024，新增 6,898 个可训练参数，训练 1,000 步。按验证集选第 800 步。[参数](../../../models/cube_vlm/spatial54/align.pt)和[训练结果](alignment.json)已保存。随机单段测试的朝向错误从 340 降到 35，优先展示少见面时从 124 降到 6，两组各 16,384 个姿态。

旧 512 局作为开发集调整接受条件。[复测记录](aligned_replay.json)均为最多四段、首次接受，三列依次为正确、误判、未完成。

| 方法 | 正确 | 误判 | 未完成 |
|---|---:|---:|---:|
| 上一轮 | 505 | 3 | 4 |
| 朝向校正，保留原门槛 | 507 | 1 | 4 |
| 所有候选都提高门槛 | 495 | 0 | 17 |
| 对需物理修正的候选提高门槛 | 503 | 0 | 9 |

[最终策略](../../../scripts/active_spatial_memory.py)要求全部位置有观测，合法状态的最佳与次佳分数差至少 2.5，若需修改非中心格则至少 10，修正总代价至多 12。验证解法时在隐藏的真实状态上回放，误判后不会用后续观测覆盖首个决定。

## 新增 512 局变速测试

[模拟器](../../../scripts/eval_active_spin.py)使用 101000000 至 101000511 的新种子和留出的配色。每 76 帧处理一次，包含 15 次整颗魔方绕主轴转 90°，每次用 3 至 7 帧并随机改变转动进度。相邻窗口的结束与开始姿态相同。扫描器仅收到像素与上一窗口的记忆，使用已有 Cadence 从画面提取最多 16 个关键视角及其过渡帧。窗口边界仍与完整动作对齐，段内使用双向上下文。

第一段完全随机。之后每段按未写入位置、累计权重和颜色分歧推荐两个中心色，模拟操作者用真实姿态执行展示，其余动作仍随机。推荐算法看不到真实姿态或缺失面列表。两组使用相同初始状态、随机动作提案、速度和渲染噪声。首段有 270 局未展示全六面，其中 269 局的两项建议至少命中一个缺失面。

| 最多整颗转动次数 | 随机正确 | 随机误判 | 随机未完成 | 提示正确 | 提示误判 | 提示未完成 |
|---|---:|---:|---:|---:|---:|---:|
| 15 | 140 | 0 | 372 | 140 | 0 | 372 |
| 30 | 374 | 0 | 138 | 433 | 0 | 79 |
| 45 | 460 | 0 | 52 | 482 | 0 | 30 |
| 60 | 487 | 0 | 25 | 503 | 0 | 9 |

[完整结果](spin-512.json)中两组到第 60 次转动都已展示全部正面，剩余未完成局未通过置信度或覆盖检查。零次误判只适用于本批仿真。此实验没有涉及实体录像、任意斜轴连续运动或拧动单层，也未改变实时页面。

## 复现

使用[上一轮环境和缓存](README.md#复现)。最后一行是独立的 1,024 局对照命令，支持按进程恢复已保存的批次。未完成汇总的结果不计入上表。

```bash
W=models/cube_vlm/spatial54/structured.pt
A="$OUT/align54"
python scripts/check_spatial_alignment.py
python scripts/diagnose_spatial_memory.py "$CACHE" "$W" "$OUT/structure54/errors.json"
torchrun --standalone --nproc-per-node=8 scripts/train_spatial_alignment.py "$CACHE" "$W" "$A"
torchrun --standalone --nproc-per-node=8 scripts/active_spatial_memory.py "$CACHE" "$W" "$A"
torchrun --standalone --nproc-per-node=8 scripts/eval_active_spin.py .cube-local/cv3/qwen models/cube_vlm "$A/align.pt" "$A"
torchrun --standalone --nproc-per-node=8 scripts/eval_active_spin.py .cube-local/cv3/qwen models/cube_vlm "$A/align.pt" "$A" --count 1024 --seed 102000000 --windows 6 --batch 32 --compare --resume
```
