# PushWM · 接触监督的隐空间世界模型与视觉规划

**针对PushT任务，给定当前观测、目标观测及推杆（小圆）状态，如何规划动作序列，让推杆从正确位置推动物块，到达目标位置？** 同样向右推，碰到T型物块的左端或右端，物块可能朝相反方向旋转。PushWM 在训练时标注“碰到了吗”和“最先碰到哪里”，让动作条件世界模型学习这种差别。

在 500 个新仿真初态上，使用相同数量的搜索候选和相同的执行步数上限，完整方法将 DINO-WM 基线的联合成功率从 **82.33% 提高到 93.00%**，平均执行步数从 **27.99 降到 17.30**。消融显示，视觉候选器贡献了其中较大的一部分。

[看方法图](#模型怎样选动作) · [训练](docs/training.md) · [闭环评测](docs/evaluation.md) · [结果复算](docs/results.md) · [表征读出](docs/probes.md) · [下载权重与数据](https://github.com/Hera714/PushWM/releases/tag/v1.0.0)

[![三组闭环同步回放。左侧 DINO-WM，右侧 PushWM。上排对比物块朝向，中排对比推杆位置，下排对比达标步数。](docs/assets/planning-replay.gif)](docs/assets/planning-replay.gif)

每行从相同初态出发，虚线标出目标，达标后画面停在最后一步。**上排看物块朝向，中排看推杆位置**，这两组 PushWM 均在第 15 步达标，DINO-WM 到第 50 步仍未达标。下排两者都成功，DINO-WM 用了 **40 步**，PushWM 用了 **15 步**。

动图按仿真记录逐步绘制。上排选自原始验证窗口，中、下排选自独立仿真测试集。下载 [离线回放页](docs/assets/replay.html) 后用浏览器打开，可逐帧查看 36 组对照，包括仅 DINO-WM 成功和双方都未达标的样本。

## 模型怎样选动作

[![DINO-WM（上）与 PushWM（下）的在线规划架构对比](docs/assets/architecture-comparison.png)](docs/assets/architecture-comparison.png)

上图引自 [DINO-WM 原论文](https://arxiv.org/abs/2411.04983)。下图展示 PushWM 如何用视觉候选器初始化动作搜索。

1. **看当前和目标。** 冻结的 DINOv2 把每张图编码为 196 个视觉特征，推杆的位置和速度单独编码。控制器看不到物块的真实位姿、接触点或参考动作。
2. **提出推法。** 首次搜索时，视觉候选器根据两张图和推杆读数提出 1 条中心方案和 7 条扰动方案，另留 8 条常规采样方案。
3. **在隐空间试推。** DINO-WM 的 Transformer 根据每段动作递推未来特征。比较预测终点与目标的视觉和推杆特征，交叉熵方法（CEM）搜索 3 代，每代 16 条，保留前 4 条更新采样分布。
4. **执行再观察。** 每轮只执行 5 步。前三轮分别向前预测 15、10、5 步，瞄准同一到达时刻。若仍未达标，之后每轮向前预测 15 步，最多执行 50 步。

训练时在预测特征上加接触分类和首触点回归两个辅助任务。规划时移除接触头，直接按隐空间目标距离选动作。[完整输入输出图、损失函数与标注规则](docs/method.md)

## 效果与边界

下表使用预先固定的训练种子 17。每题分别用 17、29、41 三个规划种子运行。每 5 步检查一次，推杆和物块的联合位置误差小于 20 且物块角差小于 20° 才算成功。失败按 50 步计。

| 测试任务 | DINO-WM 作者权重 | PushWM | 成功率差及 95% 配对区间（百分点） | 平均步数 |
| --- | ---: | ---: | ---: | ---: |
| 新仿真，普通和变化布局各 250 题 | 1,235/1,500 · 82.33% | **1,395/1,500 · 93.00%** | +10.67 [8.26, 13.27] | 27.99 → 17.30 |
| 原始验证集，20 条轨迹的 50 个窗口 | 91/150 · 60.67% | 98/150 · 65.33% | +4.67 [−4.65, 13.82] | 35.53 → 27.57 |

两类任务都先用 25 步参考动作生成目标，再重置到起点，让模型自主推送。基线使用作者发布的 DINO-WM 权重和本项目的统一评测协议，数据不能直接与原论文表格横比。验证窗口有重叠，按来源轨迹做配对重采样，区间包含零。

**哪些改动有用？** 另做三次训练，完整方法的新仿真成功率为 93.00%、94.20%、92.60%。固定其他条件，去掉视觉候选器后最终成功率平均降低 7.42 个百分点，恢复固定规划时域后降低 1.93 个百分点。只增加接触监督的平均增量为 +0.44 个百分点，95% 区间为 [−0.02, +0.93]，尚无法确认单独的闭环收益。固定动作后，第 25 步预测特征中物块位置的线性读出误差平均降低 0.238 px。

[![PushWM 消融表。Δ 为各行联合成功率减去 DINO-WM 联合成功率，单位为百分点，附 95% 配对置信区间。](docs/assets/ablations-zh.png)](docs/assets/ablations-zh.png)

## 快速开始

### 只复算结果，无需 GPU

```bash
git clone https://github.com/Hera714/PushWM.git
cd PushWM
python -m pip install numpy==2.2.6
python -m pushwm.report
```

程序读取 [37,950 条逐次结果](results/trials.csv.gz)，复算成功率、平均步数与配对区间。计数涵盖 9 种方法设置、23 组权重与配置组合。两种无需训练的基线各执行一套任务。[完整数据表与统计方法](docs/results.md)

### 跑一次闭环

推荐 Linux 或 WSL2，Python 3.10 或 3.11。以下示例使用 CUDA 12.4 版 PyTorch。其他设备请先安装匹配的 PyTorch 与 torchvision，再安装其余依赖。

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pushwm.prepare
python -m pushwm.evaluate --suite smoke --task-batch 1 --batch 1
```

默认下载 4 个文件，约 250 MB，按 [SHA-256 清单](pushwm/assets.json) 校验。单题检查会让两种方法从同一起点各执行一次，输出在 `work/evaluations/`。没有 GPU 可加 `--device cpu`。批量大小和数值环境可能影响搜索排序。

### 重跑主实验或完整消融

只比较冻结版与基线时执行以下两行。若只需 500 个新初态，准备好默认权重后直接运行第二行并改为 `--suite fresh`。

```bash
python -m pushwm.prepare --val
python -m pushwm.evaluate --suite full --methods R PushWM --out work/pair
```

完整消融需要额外权重。以下命令一并下载训练数据和探针，评测本身不需要重新训练。

```bash
python -m pushwm.prepare --all
python -m pushwm.evaluate --suite full --methods all --train-seeds 17 29 41 --out work/eval
python -m pushwm.report --input work/eval --out work/report.json
```

| 接下来想做什么 | 从哪里开始 |
| --- | --- |
| 重训世界模型和视觉候选器 | [数据生成、训练及小规模检查](docs/training.md) |
| 调整搜索预算、理解每个对照 | [评测协议与输出文件](docs/evaluation.md) |
| 从隐状态读出位姿和接触 | [独立线性探针和 MLP](docs/probes.md) |
| 离线安装模型与数据 | 从 [Release](https://github.com/Hera714/PushWM/releases/tag/v1.0.0) 下载文件并保留原名，运行 `python -m pushwm.prepare --offline /path/to/files --all` |
| 查看实现与测试 | [命令行入口](pushwm) · [模型与规划](contact) · [测试](tests)，运行 `python -m unittest discover -s tests` |

本项目基于 [DINO-WM](https://github.com/gaoyuezhou/dino_wm) 和 [DINOv2](https://github.com/facebookresearch/dinov2)。第三方代码、数据和权重的来源、许可与改动见[署名说明](THIRD_PARTY.md)。
