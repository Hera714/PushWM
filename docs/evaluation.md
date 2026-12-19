# 在 Push-T 中比较 PushWM 与 DINO-WM

给定初始图像、目标图像和两帧的推杆位置与速度，规划器要让推杆和物块都到位。每次执行 5 步动作，再看新图重新规划。最终得分由仿真器判断。

## 先跑一题

在仓库根目录按 [README](../README.md) 配好环境、源码和权重。运行下面的命令可让两个方法从相同的初态出发，使用相同的规划种子各推一次。

```bash
python -m pushwm.evaluate --suite smoke --task-batch 1 --batch 1
```

程序会打印成功次数、执行步数和结果目录。单题只用于检查流程。默认使用 CUDA，未检测到 CUDA 时使用 CPU。上面的命令使用小批量以降低显存需求。不同设备、数值库和批量大小可能改变代价相近的候选排序。

请保留 NumPy 2.2.6。复核时，使用此版本生成的全部 550 题参考状态和首尾图像均与归档匹配。切换到 1.26.4 后，单题参考图像一致，但状态数值有微小偏差，触发了摘要检查提醒。

| 需要的输入 | 位置 |
|---|---|
| 两个方法共用的仿真器和模型定义 | `work/repo/external/dino_wm/`，项目已在 [third_party](../third_party/dino_wm) 收录所需模块 |
| DINOv2 代码与权重 | `work/repo/external/dinov2/` 和 `work/weights/hub/checkpoints/dinov2_vits14_pretrain.pth` |
| DINO-WM 基线 R | `work/weights/pusht_official_e909f0ce.pth` |
| PushWM 的预测器与视觉候选器 | `work/checkpoints/17/C.pt` 和 `work/checkpoints/17/prior.pt` |

只跑其中一种可加 `--methods R` 或 `--methods PushWM`。用 `--root` 更改工作目录。用 `--checkpoints` 指定另一个含训练种子子目录的权重目录，例如 [重新训练](training.md) 后的 `work/retrained`。

## 选择评测任务

| 参数 | 任务 | 每种配置的默认执行次数 |
|---|---|---:|
| `--suite smoke` | 第一个普通布局，规划种子 17 | 1 |
| `--suite fresh` | 250 个普通布局和 250 个变化布局 | 1,500 |
| `--suite val` | Push-T 验证集的 50 个窗口 | 150 |
| `--suite full` | 以上两个正式评测集，分别计分 | 1,650 |

**新仿真**使用 [生成器](../contact/sim.py) 采样初始位姿和推送脚本。变化布局增加物块偏离桌面中心的距离和推杆斜向偏移。程序核对 [500 题的起点与参考动作](../contact/pusht_fresh.npz)，然后以保存的浮点精度重置环境。普通布局的任务编号从 301000000 开始，变化布局从 402000000 开始，各连续取 250 题，无须下载训练视频。

**验证集回放**需要 `work/repo/data/pusht_noise/val/` 下的 `states.pth`、`velocities.pth`、`rel_actions.pth` 和 `seq_lengths.pkl`。按 DINO-WM 的 [取题规则](../contact/cp_val.py) 用种子 99 抽取 50 个窗口，共来自 20 条轨迹，其中 28 对窗口在时间上重叠。重复抽样计算区间时应保留同一来源的全部窗口和规划种子。这里采用本项目的统一搜索预算，分数不能直接与原论文比较。

两类任务都先执行 25 步参考动作以构造目标，再重置到相同起点。计分阶段模型看不到原动作和物块真值。模型可选择不同的路线，最多执行 50 步。若日志提示参考图像或状态摘要不匹配，先检查环境版本，单列本次结果。

## 运行完整对照

只比较发布权重与作者基线，可执行

```bash
python -m pushwm.evaluate --suite full --methods R PushWM --out work/pair
```

运行完整消融前，请确认三个训练种子目录各有 `A.pt`、`E.pt`、`P.pt`、`C.pt`、`prior.pt`。如仅有完整模型权重，可按[训练说明](training.md)补齐。

```bash
python -m pushwm.evaluate --suite full --methods all \
  --train-seeds 17 29 41 --plan-seeds 17 29 41 --out work/eval
python -m pushwm.report --input work/eval --out work/report.json
```

| 方法 | 预测器 | 视觉候选 | 前三轮预测步数 | 回答的问题 |
|---|---|---|---|---|
| R | 作者权重 | 关 | 15、15、15 | 原始预测器在相同候选数下的表现 |
| R15 | 作者权重 | 关 | 15、10、5 | 只改时域的影响 |
| RP15 | 作者权重 | 开 | 15、10、5 | 对原始预测器加入视觉候选的影响 |
| AP15 | A，普通续训 | 开 | 15、10、5 | 只用隐空间预测损失续训的影响 |
| Event | E，增加事件监督 | 开 | 15、10、5 | 单独监督是否接触 |
| Point | P，增加位置监督 | 开 | 15、10、5 | 单独监督首触点位置 |
| NoV | C，双重接触监督 | 关 | 15、10、5 | 从完整模型移除视觉候选 |
| Rolling | C，双重接触监督 | 开 | 15、15、15 | 从完整模型移除时域调整 |
| PushWM | C，双重接触监督 | 开 | 15、10、5 | 完整方法 |

训练种子决定权重，规划种子决定搜索噪声。R 和 R15 不依赖训练，分别只在第一个训练种子目录下运行一套任务。全量共 `(2 + 7 × 3) × 550 × 3 = 37,950` 次闭环。训练种子 17 的 PushWM 与 R 在 500 个新初态上的比较是主结果。比较 PushWM 和 AP15 才能估计接触监督相对于普通续训的增量。

## 从结果到轨迹

每轮 CEM 搜索 3 代，每代 16 条候选，保留代价最低的 4 条更新分布。视觉候选器只替换第一次决策第一代的后 8 条。代价为预测终点与目标的视觉特征均方误差加推杆特征均方误差。第四轮起所有方法都向前预测 15 步。每执行 5 步，检查推杆与物块的四维联合位置误差是否小于 20，且物块最短角差是否小于 20°。首次满足时停止，失败计 50 步。

请为 `--out` 选择一个新目录。省略时默认写入 `work/evaluations/<时间戳>/`。以完整对照为例，可按下面的顺序检查结果。

1. `work/eval/summary.json` 汇总每个训练种子、方法和任务来源的成功率及平均步数。`success_rate` 是 50 步内联合成功率，`success_by15_rate` 是 15 步内联合成功率，均用 0 到 1 表示。
2. `work/eval/17/PushWM/heldout-29/results.jsonl` 对应训练种子 17、规划种子 29 和普通布局。按 `split`、`task_id`、`seed` 与 R 的记录配对。主指标看 `success`，仅物块达标记作 `block_success`。
3. 同目录 `protocol.json` 记录输入摘要、模型和搜索配置。`traces/` 里的 NPZ 保留动作、状态、候选、分数和选择索引。状态依次为推杆横纵坐标、物块横纵坐标、物块角度（弧度）和推杆横纵速度。
4. 写入 `verified.json` 前，程序从原始观测重新生成视觉候选，用已存分数核对采样和动作选择，复放动作并核对每一步的物理状态、停止时刻和终点指标。该检查不重复运行预测器评分，也不增加测试次数。
