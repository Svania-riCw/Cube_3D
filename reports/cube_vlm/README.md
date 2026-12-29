# 自由翻转魔方 · 实拍与仿真复测

[Qwen 相比 YOLO 的实际收益，以及空间记忆如何训练和推理](spatial54/vlm_vs_yolo.md)

[当前实拍 v4 的能力、VLM 训练、同录像对照与具身路线](spatial54/camera_v4/README.md)

[空间记忆实拍盲测与记录说明](live/spatial.md)

[变速翻转下的朝向校正与主动补看](spatial54/active.md)

[54 格空间记忆训练与 512 局仿真复原验收](spatial54/README.md)

[新版手持定位、多帧复核和 31 帧姿态训练](handheld/README.md)

[实时扫描、四角定位对照与实物盲测](live/README.md)

[训练及复测状态](status.json) · [演示画面](../../demo/CUBE_Spin.jpg) · [现场演示指南](../../demo/CUBE.md)

只在手里翻转整颗魔方，不转动其中任何一层。目标是从观察序列恢复同一个物理状态。使用标准白、红、绿、黄、橙、蓝配色。最终验收把求出的每一步应用到生成器保留的原始打乱状态，检查六面是否完全同色。仅检查估计状态能否求解会高估效果。

## 浏览器实拍五组复测

五个不同打乱状态各录一段自由翻转、一段六面短停，共 10 段 1280×720 视频。原有固定色值在第 1 组未能稳定聚合绿面，在第 2–4 组漏检偏紫的蓝面，仅第 5 组两段均出解。改为从每段视频的色块独立估计色相峰值，保留原有 VLM 权重与多帧投票。预览按单帧估计色相，整段复测按视频估计。两段之间不交换颜色、朝向或候选状态。

| 组别 | 自由翻转帧数 | 六面短停帧数 | 两段一致格数 | 解法步数 |
|---|---:|---:|---:|---:|
| 1 | 530 | 460 | 54/54 | 21 |
| 2 | 700 | 547 | 54/54 | 22 |
| 3 | 440 | 472 | 54/54 | 21 |
| 4 | 496 | 498 | 54/54 | 19 |
| 5 | 354 | 535 | 54/54 | 20 |

10 段均无色块校正，20 个奇偶帧子集均与整段状态一致。用 cubejs 从识别状态执行五条解法，均复原到六面同色。按 350 毫秒间隔、640 像素宽的 JPEG 模拟采集页抽帧，10 段均满足六种中心色各命中至少两次。实际浏览器的抽帧时间受网络和设备负载影响。

本批用于调整颜色估计，结果衡量同局双片的一致性。没有独立的实体魔方真值或实物转层验证。原始录制与逐局明细保留在本地私有目录，未打包进展览页。

## 首次实拍验收

同一局拍了两次。第一段用于排错和相机配色校准，第二段在冻结首次融合参数后单独推理，随后才比对。两次都检测到水平镜像。样本只代表一个打乱状态，不能估计换魔方、换环境后的准确率。

| 片段 | 总帧数 | 检出候选面的帧数 | 候选面数 | 校正格数 |
| --- | ---: | ---: | ---: | ---: |
| 自由翻转 18.13 秒 | 544 | 502 | 611 | 3 |
| 六面短停 24.83 秒 | 745 | 681 | 714 | 0 |

固定居中裁剪首次在 218 个采样帧上无法形成可用序列。现在使用全画幅重叠窗口检测四角，透视校正后读取九格。实拍由校准后的颜色观测主导，Qwen3-VL 融合权重为 0.12，中心单独处理白底蓝标志。将同面画面按四种旋转对齐，分别校验原图和镜像的物理合法性。

初版第一段奇数帧受蓝面单帧误检影响，未出解。将至少两帧支持的检查提前至候选筛选后，两段完整视频及四个奇偶帧子集得到相同状态。子集只检验抽帧稳定性。[最终状态及解法](../../continuum/real_case.json) 经 Python、cubejs 和网页转层核验，在线及离线浏览器均播放到六面同色。[第 02 章实拍局](../../demo/CUBE_Real.jpg) 不含私人视频。尚未验证实体转层。

在工程根目录运行下列命令。两段拍摄期间只允许整颗转动，保持打乱状态不变。JSON 不保存图片。默认读取前 1800 帧，长视频可指定 `--end`。导出前核对两个完整结果及四个子集。

```bash
export PYTHONPATH="$PWD/src:$PWD/.cube-local/cv3/lib:$PWD/.cube-local/packages"
out=.cube-local/cv3/physical
python scripts/track_cube_video.py real.mp4 "$out/free.json" --base "$MODEL"
python scripts/track_cube_video.py real1.mp4 "$out/paused.json" --base "$MODEL"
node scripts/verify_cube_capture.cjs "$out/free.json" "$out/paused.json" "$out/verified.json"
```

## 时序仿真

| 场景 | 局数 | 首轮通过 | 延长观察 | 最终通过 | 错误解法 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧方向模型，第 8200 步 | 128 | 116 | 未启用 | 116 | 0 |
| 新时序模型，固定节奏 | 256 | 256 | 0 | 256 | 0 |
| 变速，每个姿态最多补两张近正面图 | 256 | 254 | 2 | 256 | 0 |
| 新打乱，变速、持续遮挡和彩色背景 | 256 | 255 | 1 | 256 | 0 |

[逐组指标](temporal/results.json) · [原始打乱和解法](temporal/replays.json) · [方向准确率](temporal/pose_dev.json) · [给定转动方向的四角误差](temporal/tracker_validation.json)

固定和普通变速复用相同的 256 颗魔方。前 128 颗参与迭代，后 128 颗用于复测。持续遮挡组另取 256 个种子，最后 128 颗首次测试全通过。每段先展示 22 个姿态，操作者优先展示较少出现的面。存在歧义才继续观察同一颗魔方 10 个姿态。普通变速的两局多用 163 帧，持续遮挡的一局多用 76 帧。一次旧画面与新标签错配的计分已作废，后续在观测中记录画面校验值并在评分前核对。运行 `node scripts/verify_video_trials.cjs` 可从原始打乱独立核验。

时序网络结合卷积和双向 GRU，估计 24 种姿态和 7 种整颗转动。开发集完整姿态轨迹准确率 63.3%，逐姿态 97.7%。重复观测能纠正部分方向错误。解码器检查棱角块唯一性、朝向和置换奇偶性，比较前两种合法状态的分差。转层使用 Kociemba。[模型权重](../../models/cube_vlm/temporal)

```bash
R="$C/iter2"
torchrun --standalone --nproc-per-node=8 scripts/train_temporal_cube.py "$C/data" "$R/video" --steps 4800
torchrun --standalone --nproc-per-node=4 scripts/train_temporal_cube.py "$C/data" "$R/long" --length 12 --batch 16 --steps 4000 --initial "$R/video/best.pt" --lr .00055
torchrun --standalone --nproc-per-node=4 scripts/train_view_track.py "$C/data" "$R/project"
torchrun --standalone --nproc-per-node=8 scripts/cube_cadence.py "$C/data" "$R/cadence"
python scripts/scan_video_cube.py "$MODEL" "$C/cube-lora" "$R/long/best.pt" "$R/project/best.pt" "$C/high" "$R/retest" --cadence "$R/cadence/best.pt" --extra 2 --extend --start 0 --end 256
python scripts/eval_video_scan.py "$R/retest" "$C/high" --start 0 --end 256
python scripts/check_video_cube.py
```

持续遮挡组用 `scripts/cube_vlm_data.py` 中的 `build(folder, 'test', 93741000, 256, 192)` 在空目录创建图集。将采集和计分命令中的输入都指向该目录，采集时加 `--seed 184263 --stress`。固定节奏去掉 `--cadence` 及其路径、`--extra 2` 和 `--extend`。

## 早期基线

| 输入 | 样本数 | 通过原状态回放 | 需补看 | 输出错误解法 |
| --- | ---: | ---: | ---: | ---: |
| [已裁面图，乱序且各面随机旋转](free_spin.json) | 256 | 243 | 13 | 0 |
| [带遮挡、模糊与回看动作的仿真序列](simulated_sequence.json) | 64 | 57 | 7 | 0 |

两行来自同一批留出魔方。第二行取其中前 64 颗，每颗生成 43 帧。共 2,752 帧，其中 2,320 帧通过四角检测与几何筛选。合成相机使用简单背景、透视投影、运动模糊和手指形遮挡。这里的数字只适用于这套仿真条件。

读色基座采用 Qwen3-VL-4B-Instruct，LoRA 训练 2,949,120 个参数。将图像视觉 token 投影到六个颜色词，得到每格的六类分数。训练集包含 18,432 个不同的打乱样例、110,592 张 96×96 面图。按验证集选出的第 500 步权重处理过 96,000 张。测试使用留出的第 5 套调色板和独立随机种子，输入 192×192，每格聚合 4 个视觉 token。方向未知时，按中心分面、平衡每种颜色的数量，再校验各面四种旋转组合、棱角块唯一性、朝向和置换奇偶性。保留歧义时请求补看。求解用 Kociemba。

[已知面序及朝向的参考实验](ordered96.json) 单独记录在 96×96 输入上做物理约束投影的结果。这种条件没有涵盖自由翻转。文件中的单张无标签探针没有参与计分。

## 两组四卡实验

- **方向组**使用同一颗魔方的两张透视图，训练识别前后各自的 24 种朝向和 7 类整颗转动。类别包括静止、左右、上下与两个方向的侧滚。遮挡强度随阶段提高。相机参数在所有朝向间共享，验证和测试各自使用独立机位。
- **逻辑组**按真实棱块与角块的有序关系排列图像小块，学习识别不可能的配色、重复块以及错转一面的候选状态。任务分数衡量识别错误候选的能力。复原成功率另算。
- **联合复测**用方向组的转动和姿态分数辅助挑帧，逻辑组复查几何求解器给出的对齐结果。如果候选冲突，尝试重复出现的观测，仍有歧义就暂缓输出。此次对照同时改变了候选筛选与重试策略，不能把全部差异归给某一个模型。

状态文件的 `latest` 和 `best` 是验证指标，`held_out` 是单任务留出测试。联合评测的 `integration` 沿用前 64 颗，`confirmation` 另取第 65 至 128 颗。只有 `complete` 为 true 时才有整组结果。各组使用的权重步数见 `snapshots`。现用仿真回放来自时序模型的变速多帧版本。

## 复现入口

在工程根目录设置 `PYTHONPATH=src`。本次使用 PyTorch 2.6、Transformers 4.57.3、PEFT 0.18、OpenCV、SciPy、ONNX Runtime 与 kociemba。基座目录 `MODEL` 对应 Qwen/Qwen3-VL-4B-Instruct 的版本 `ebb281ec70b05090aa6165b016eac8ec08e71b17`。`C` 为可写实验目录。每台机器只需存一份基座。

```bash
export PYTHONPATH=src
for size in 96 192; do
  folder="$C/data"
  if [ "$size" = 192 ]; then folder="$C/high"; fi
  for shard in 0 1 2 3; do
    python scripts/cube_vlm_data.py "$folder" --shard "$shard" --size "$size"
  done
done
torchrun --standalone --nproc-per-node=4 scripts/train_cube_vlm.py "$MODEL" "$C/data" "$C/cube-lora"
python scripts/check_vlm_decode.py
python scripts/eval_free_spin.py "$MODEL" "$C/cube-lora" --data "$C/high" --out "$C/freetest"
python scripts/simulate_free_spin.py "$MODEL" "$C/cube-lora" "$C/high" "$C/spin" --count 64
```

方向与逻辑训练用 `scripts/run_cube_vlm_window.sh motion` 和 `scripts/run_cube_vlm_window.sh logic`，分别指定四张不同的 GPU，导出 `MODEL`、`C`、`END_EPOCH`（结束时间的 Unix 秒数）。脚本按验证集选最佳权重，并保留两套交替写入的断点。已部署任务从预跑断点续训。重新仿真时加 `--spatial "$C"` 即可同时使用两组权重。仅开启重复观测重试时使用 `--retry`。
