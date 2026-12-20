# PushWM · 接触感知表征与视觉候选引导的隐空间规划

面向 **Push-T** 视觉推物操作任务，给定当前观测、目标观测及推杆（末端执行器）状态，规划器需要决定推杆从哪一侧切入并推动 T 型物块到达目标位姿。相同动作方向下，作用于物块左端或右端会产生相反的旋转趋势。**PushWM** 在 **DINO-WM** 框架上协同引入三项改进：训练期增加**接触辅助监督**（二元接触事件分类与首触点坐标回归），规划期用轻量**视觉候选器**热启动 CEM 搜索，闭环执行期采用目标对齐的**收缩规划时域**。

在 500 个独立新仿真初态（统一搜索预算与执行上限）上，PushWM 将 DINO-WM 作者权重的联合成功率（推杆与物块同时达标）从 **82.33%** 提升至 **93.00%**，平均执行步数从 **27.99** 降至 **17.30**。3 种子消融表明，闭环增益主要来自视觉候选初始化与时域调度，接触监督则改善了隐状态的物理可读性。

[方法概览](#规划与训练流程) · [训练](docs/training.md) · [闭环评测](docs/evaluation.md) · [结果复算](docs/results.md) · [表征读出](docs/probes.md) · [权重与数据](https://github.com/Hera714/PushWM/releases/tag/v1.0.0)

[![三组闭环同步回放。左侧 DINO-WM，右侧 PushWM。上排对比物块朝向，中排对比推杆位置，下排对比达标步数。](docs/assets/planning-replay.gif)](docs/assets/planning-replay.gif)

每行从同一初态出发（虚线标出目标位姿），达标后定格在终止步。 **上排（物块朝向）与中排（推杆位置）** 中，PushWM 均在 15 步达标，DINO-WM 跑满 50 步仍未完成；**下排**两者均成功，DINO-WM 用时 **40 步**，PushWM 用时 **15 步**。回放按真实仿真日志逐步绘制（上排取自原始验证窗口，中、下排取自独立测试集）；下载[离线回放页](docs/assets/replay.html)可在浏览器逐帧检视全部 36 组样本（含基线独胜与双方失败案例）。

## 规划与训练流程

[![DINO-WM（上）与 PushWM（下）的在线规划架构对比](docs/assets/architecture-comparison.png)](docs/assets/architecture-comparison.png)

*上图引自 [DINO-WM 原论文](https://arxiv.org/abs/2411.04983)；下图为 PushWM 的视觉候选器热启动 CEM 架构。*

1. **状态与目标编码：** 冻结的 DINOv2 将当前与目标图像各编码为 196 个视觉 token，推杆位置与速度经独立分支映射为本体特征；规划器全程不可见物块真实位姿、接触点或参考动作。
2. **视觉候选初始化：** 首轮规划时，双分支 MLP 视觉候选器依据当前/目标图像与推杆状态输出 1 条中心动作序列及 7 条扰动序列，与 8 条常规采样序列组成初始种群。
3. **隐空间 CEM 规划：** 动作条件动力学 Transformer 在隐空间递推未来特征，以预测终点与目标的视觉及本体特征距离作为代价，执行 3 代 CEM 搜索（每代 16 条候选，精英集 Top-4 更新分布）。
4. **闭环滚动执行：** 每轮仅执行首段 5 步后重新观测。前三轮规划时域依次为 15、10、5 步（对齐同一目标时刻）；若仍未达标，后续每轮前瞻 15 步，上限 50 步。

训练阶段在预测隐特征上附加**接触分类**与**首触点回归**两个辅助头；推理规划阶段移除辅助头，仅按隐空间目标距离选动作。[完整输入输出、损失函数与标注规则](docs/method.md)

## 实验结果与消融

**评测协议：** 两类测试任务均以 25 步参考动作生成目标，重置初态后交由模型闭环执行。每题使用 3 个规划种子（17、29、41），每 5 步判定一次：推杆与物块联合位置误差 `< 20`（请补充实际单位）且物块角差 `< 20°` 记为成功，失败按 50 步计入均值。所有对比均在本项目统一协议下重测，不直接与原论文表格横比。

### 主结果（预固定训练种子 17）

| 测试集 | DINO-WM（作者权重） | PushWM | Δ 成功率（95% CI, pp） | 平均步数 |
| --- | ---: | ---: | ---: | ---: |
| 独立仿真测试集（500 初态，常规/变化布局各半） | 82.33%（1,235/1,500） | **93.00%（1,395/1,500）** | +10.67 [8.26, 13.27] | 27.99 → 17.30 |
| 原始验证集（20 轨迹 / 50 窗口） | 60.67%（91/150） | 65.33%（98/150） | +4.67 [−4.65, 13.82] | 35.53 → 27.57 |

*注：原始验证窗口存在时序重叠，配对置信区间按来源轨迹重采样计算，区间包含零。*

### 消融结论（3 个独立训练种子：17、29、41）

完整方法在 3 个训练种子下的新仿真成功率分别为 **93.00% / 94.20% / 92.60%**（均值 **93.27 ± 0.83%**）。受控消融显示各组件贡献分化明显：

* **视觉候选初始化是首要增益来源：** 移除候选器（`NoV`）后，新仿真成功率平均下降 **7.42 个百分点**。
* **目标对齐的收缩时域带来稳定辅助收益：** 恢复固定 15 步滚动时域（`Rolling`）后，成功率平均下降 **1.93 个百分点**。
* **接触辅助监督改善物理可读性，但单独闭环收益尚不显著：** 相比无接触监督基线（`AP15`），引入接触监督的平均增量为 **+0.44 个百分点**（95% CI `[−0.02, +0.93]`）；在固定动作回放中，第 25 步预测特征的物块位置线性探针误差平均降低 **0.238 px**。

[![PushWM 消融表。Δ 为各行联合成功率减去 DINO-WM 联合成功率（百分点），附 95% 配对置信区间。](docs/assets/ablations-zh.png)](docs/assets/ablations-zh.png)

*注：图中 `Event` / `Point` 对应保留单路辅助监督的消融变体；完整数值表与统计检验见[结果复算说明](docs/results.md)。*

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

本项目基于 [DINO-WM](https://github.com/gaoyuezhou/dino_wm) 和 [DINOv2](https://github.com/facebookresearch/dinov2)。第三方代码、数据和权重的来源、许可与改动见[署名说明](THIRD_PARTY.md)。
