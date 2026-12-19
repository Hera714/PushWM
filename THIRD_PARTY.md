# 来源、许可和修改说明

## DINO-WM 与 Push-T

本项目以 Gaoyue Zhou、Hengkai Pan、Yann LeCun、Lerrel Pinto 的 [DINO-WM 论文](https://arxiv.org/abs/2411.04983) 和[作者代码](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c)为基础。

- [third_party/dino_wm](third_party/dino_wm) 收录 Push-T 仿真器、数据预处理、视觉世界模型及直接依赖。保留原 [MIT 许可](third_party/dino_wm/LICENSE)。环境包入口省去了其他环境的注册，文本行尾统一为 LF。
- [DINO-WM 数据与原始权重](https://osf.io/bmw48/) 由原作者按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布，许可可查 [OSF 项目元数据](https://api.osf.io/v2/nodes/bmw48/)。使用数据或改编权重时请保留署名、来源和修改说明。原作者未为本项目背书。
- 基线资源从 `checkpoints/outputs.zip` 中的 `outputs/pusht/checkpoints/model_latest.pth` 提取。仅保留逐字节相同的推理参数存储块，去除 Python 对象、优化器等内容。PushWM 预测器和训练对照在此基础上续训。视觉候选器与探针使用本项目生成的仿真训练样本。
- [原始 Push-T 数据](https://osf.io/download/k2d8w/) 只重打包本实验需要的文件。包括训练缓存使用的 880 个视频、对应分区的状态与动作张量，以及构造验证题所需的四个文件。保留原目录和编号，省略预计算 tokens、绝对坐标动作和无关视频。数据源归属和许可不变。

## DINOv2

[third_party/dinov2](third_party/dinov2) 使用 [Meta DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) 的 ViT-S/14 模型及必要依赖。本地 `hubconf.py` 仅导出所需的编码器，文本行尾统一为 LF。保留 [Apache 2.0 许可](third_party/dinov2/LICENSE)。[原始图像编码器权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) 未经修改，训练时保持冻结。
