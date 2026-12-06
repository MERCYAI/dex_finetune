# Dex Finetune

[English](./README.md) | [中文](./README_zh.md)

面向 DexJoCo 灵巧手操作的 **FastWAM 与 π0.5 后训练**，支持 **22D 动作**和 **23D 本体状态**。由 [Baqiao Deng](https://github.com/MERCYAI) 维护。

## 分支

| 方法 | 分支 | 训练指南 |
| --- | --- | --- |
| FastWAM-22D | [main](https://github.com/MERCYAI/dex_finetune/tree/main) | [训练指南与实验记录](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md) |
| π0.5 LoRA | [pi05-finetune](https://github.com/MERCYAI/dex_finetune/tree/pi05-finetune) | [六任务联合训练](https://github.com/MERCYAI/dex_finetune/blob/pi05-finetune/openpi/README.md#six-task-joint-training) |

各分支使用**独立环境**安装。数据集与预训练权重需单独准备，再按对应指南操作。

按需选择下方对应实现；若两者都需要，请分别克隆并使用独立环境：

```bash
git clone --branch main --single-branch https://github.com/MERCYAI/dex_finetune.git dex_finetune-fastwam
git clone --branch pi05-finetune --single-branch https://github.com/MERCYAI/dex_finetune.git dex_finetune-pi05
```

## FastWAM 主要功能

- 支持六个 DexJoCo 任务、主视角/腕部双相机和 LeRobot v3 数据。
- 独立的 Video、**6D Arm**、**16D Hand** 专家及选择性预训练权重迁移。
- 视频与动作联合训练，冻结 VAE 并使用预计算文本嵌入。
- TensorBoard 监控、训练状态恢复及 WebSocket 推理接口。

## 当前状态

- **FastWAM：**已完成一次 20 步联合后训练验证，尚未验证策略收敛或完整任务成功率；现有 ZeRO-3 检查点仍需完成导出适配后才能用于推理。
- **π0.5：**已提供六任务训练代码与配置，尚未报告完整训练结果或任务成功率。

[FastWAM 任务配置](./configs/task/dexjoco_joint_2cam224_1e-4.yaml) · [推理对接说明](./docs/dexjoco_22d_porting/06_inference_integration.md) · [开发文档](./docs/dexjoco_22d_porting/)

## 致谢

本项目基于 [FastWAM](https://github.com/yuantianyuan01/FastWAM)、Wan、[DexJoCo](https://dexjoco.github.io/) 和 [OpenPI](https://github.com/Physical-Intelligence/openpi)，部分评测工具继承自 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)。请保留原作者署名，并引用 [FastWAM 论文](https://arxiv.org/abs/2603.16666)。

原始 [LICENSE](./LICENSE) 和第三方声明均已保留，各分支内的组件继续遵循各自的许可证与使用条款。
