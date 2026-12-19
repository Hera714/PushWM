# 训练 PushWM

PushWM 从作者发布的 Push-T DINO-WM 权重开始。冻结 DINOv2，分别训练动作条件世界模型和视觉候选器。前者回答「执行这串动作后会变成什么样」，后者根据起点和目标提出一组动作。规划时用世界模型给候选打分，训练用的接触头不参与推理。

## 1. 准备输入

```bash
python -m pushwm.prepare --train --val
```

先按 [README](../README.md) 安装环境、获取上游代码和权重。所有命令都在仓库根目录运行。**重训还需要原始 Push-T 数据**。固定抽样只用到 880 条视频，保留它们在原始数据集中的文件名和编号。状态、速度、动作三个张量需要保留全部 18,685 条轨迹的行号。

```text
work/
├── repo/
│   ├── external/
│   │   ├── dino_wm/
│   │   └── dinov2/
│   └── data/pusht_noise/train/
│       ├── states.pth
│       ├── velocities.pth
│       ├── rel_actions.pth
│       └── obses/episode_*.mp4
└── weights/
    ├── hub/checkpoints/dinov2_vits14_pretrain.pth
    └── pusht_official_e909f0ce.pth
```

默认用一张 CUDA 卡，支持 BF16 时启用混合精度。完整训练的三份 FP16 图像特征合计约 19.7 GiB，另需预留训练数据、权重和中间结果的空间。生成最大的一份仿真缓存时，单个特征张量约占 11.4 GiB 主存。主存紧张时可先降低 `--workers`。

## 2. 先跑小规模检查

```bash
python -m pushwm.train prepare --root work --smoke --workers 2
python -m pushwm.train fit --root work --smoke --seed 17
python -m pushwm.evaluate --root work --checkpoints work/smoke/checkpoints --suite smoke
```

这组命令使用 32 条仿真训练轨迹、4 条仿真开发轨迹、16 条动作扰动分支、32 个长窗口示范，以及 4 条训练视频和 1 条开发视频。世界模型仅更新 2 步，候选器仅训练 1 轮。输入仍来自上面的完整数据目录。小规模训练结果写到 `work/smoke/`，只用于检查流程。无 CUDA 时可给三条命令都追加 `--device cpu`。

## 3. 生成完整训练缓存

以下两种准备方式**任选一种**。从原始数据独立训练时运行

```bash
python -m pushwm.train prepare --root work --workers 5
```

若已有发布版的候选器，希望与它共享输入投影和采样扰动，则运行

```bash
python -m pushwm.train prepare --root work --workers 5 \
  --calibration-from work/checkpoints/17/prior.pt
```

`--calibration-from` 只取训练集的 PCA 均值、投影矩阵和扰动协方差的 Cholesky 因子。候选网络从随机初始化开始训练。省略该选项时，程序用仿真训练集重新计算 PCA，并按固定种子 17 在训练集短窗口上拟合一个仅用推杆信息的回归器，用其动作残差估计扰动协方差。所有训练种子共用这一份标定。

| 缓存文件 | 数据来源 | 用途 |
|---|---|---|
| `work/cache/sim.pt` | 13,500 条随机仿真轨迹，前 12,825 条训练，后 675 条开发 | 预测损失、接触标注、视觉候选器的短窗口和 PCA |
| `work/cache/raw.pt` | `pusht_noise/train` 中前 80 个来源组抽 800 个视频用于训练，随后 20 个来源组抽 80 个视频用于开发，每个视频抽 4 个窗口 | 3,200 个训练窗口和 320 个开发窗口，只用于隐状态预测和开发集检查 |
| `work/cache/twins.pt` | 复用前 6,400 个仿真训练起点，改变前四段动作，保留末段撤回动作 | 增加视觉候选器的短窗口示例 |
| `work/cache/demo.pt` | 单独生成 12,288 个训练起点，索引 20,000 至 32,287 | 用离线仿真选择能在 15 步内接近第 25 步目标的动作 |

每个阶段都会同时写出同名 JSON。若已有部分缓存，用 `--stages` 指定剩余阶段，例如 `python -m pushwm.train prepare --root work --stages twins demo`。程序按表中顺序执行所选阶段。生成 `twins` 需要 `sim`，生成 `demo` 需要 `sim` 和 `twins`。已有文件不会被覆盖。

## 4. 训练并评测

只训练完整方法时执行

```bash
python -m pushwm.train fit --root work --seed 17 --output work/retrained
python -m pushwm.evaluate --root work --checkpoints work/retrained --suite fresh
```

如需从头完成三次训练和所有消融，可改用下面这组命令。选用新的输出目录，保留发布权重和前面的训练结果。

```bash
for seed in 17 29 41; do
  python -m pushwm.train fit --root work --seed "$seed" \
    --arms C A E P prior --output work/ablations
done
python -m pushwm.evaluate --root work --checkpoints work/ablations \
  --suite full --methods all --train-seeds 17 29 41 --plan-seeds 17 29 41
```

完整评测还需准备 `pusht_noise/val`。训练种子控制模型学习，规划种子控制搜索采样。见 [闭环评测](evaluation.md)。

若省略 `--output`，每个种子的权重默认写到 `work/checkpoints/<seed>/`。默认 `--arms C prior`。如已完成完整方法，只需在同一输出目录追加 `--arms A E P`。下表给出各文件的含义。

| 文件 | 接触事件系数 | 首触点系数 | 用途 |
|---|---:|---:|---|
| `C.pt` | 0.025 | 0.05 | PushWM、关闭视觉候选、改回固定时域 |
| `A.pt` | 0 | 0 | 只做隐状态预测续训 |
| `E.pt` | 0.025 | 0 | 仅增加接触事件监督 |
| `P.pt` | 0 | 0.05 | 仅增加首触点监督 |
| `prior.pt` | — | — | 按种子共享的视觉候选器 |

### 世界模型如何学习

每条轨迹包含 25 个二维动作，每 5 步编码一次图像和推杆读数。训练时随机截取连续三段，从当前观测递推预测未来 5、10、15 步的特征。视觉编码器保持冻结，预测器、动作编码器和推杆编码器共同更新。对齐目标分支停止梯度。

每批 8 条轨迹中有 6 条自生成、2 条原始数据。全部样本参与隐状态均方误差。自生成轨迹另外记录每段 50 个物理子步的碰撞，以二元交叉熵监督接触事件。仅当首次触碰是新接触、没有多点歧义且触点位于物块轮廓上时，才用 Smooth L1 监督物块局部坐标。原始 Push-T 窗口缺少接触标注，不计入分类或回归。

所有对照从同一 DINO-WM 权重开始，使用 AdamW 更新 1,000 步，主干学习率为 `1e-5`，接触头学习率为 `1e-3`。相同训练种子的四个预测器共用抽样顺序。可比较输出 JSON 中的 `train_schedule_sha256`。部署只读取主模型文件，`*.aux.pt` 单独保存训练头。训练结束会重载权重并与上游递推实现核对。

### 候选器如何学习

图像特征经训练集 PCA 取前 8 个主方向，再做 2 × 2 空间平均池化。视觉分支读取起始特征和目标相对起始的差，推杆分支读取起点、目标及其差值，并屏蔽目标速度。MLP 输出三段二维动作，每段保持 5 步。

每轮训练混合 0 → 15、10 → 25 和 0 → 25 三类图像对，每类 19,225 个样本位。前两类分别取对应三段的动作均值。第三类将 25 步参考动作压成 15 步，离线比较五种分配方案，选推杆和物块终点联合位置平方误差加 `(55 × 角差弧度)²` 最小的方案。长窗口的 12,288 个示范循环取样。因此每轮有 57,675 个样本位，共来自 25,113 个不同的自生成初态。

候选器用 AdamW 训练 18 轮，批量 512，学习率 0.0015。损失为逐段动作均方误差加 0.5 倍三段动作和的均方误差。规划阶段看不到训练示范和候选标签。

## 5. 怎样核对复现

运行 `python -m unittest discover -s tests -p 'test_train.py'` 可离线检查采样顺序、接触标签、回归掩码、训练数据混合与候选目标排列。对照时记录数据版本、训练和规划种子及 GPU 精度。不同环境的仿真、PCA 分解与浮点误差可能改变模型输出。新训练的结果应独立评测，仓库中的冻结版数字只适用于对应的原始权重。
