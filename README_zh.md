# Dex Finetune · π0.5

[English](./README.md) | [中文](./README_zh.md)

面向 **DexJoCo 灵巧手操作**的 π0.5 LoRA 后训练，支持**六个单臂任务联合训练**、**22 维动作**和 **23 维本体状态**。由 [Baqiao Deng](https://github.com/MERCYAI) 维护。

> **分支说明：**这是 Dex Finetune 的 π0.5 后训练专用分支，FastWAM 实现见 [main](https://github.com/MERCYAI/dex_finetune/tree/main)。各分支请安装独立环境。

## 主要功能

- 联合训练六个任务，使用前视与腕部图像及语言指令。
- 按任务均衡采样，不受各数据集帧数影响。
- 使用任务均衡采样计算联合训练的共享归一化统计。
- 对齐 LeRobot 数据的相机字段，并分别解析各数据集的任务提示。

## 使用

准备数据集和 π0.5 基座权重，在 `openpi/config.yaml` 中设置本地路径。详见：

- [环境配置与训练指南](./openpi/README.md)
- [六任务联合训练](./openpi/README.md#six-task-joint-training)
- [训练配置](./openpi/src/openpi/training/dexjoco_configs.py)

## 致谢

基于 [DexJoCo](https://dexjoco.github.io/) 和 [OpenPI](https://github.com/Physical-Intelligence/openpi)，本仓库新增六任务数据加载与联合训练配置。保留原始 [LICENSE](./LICENSE) 和第三方声明，OpenPI 及其他组件继续遵循各自的许可证与使用条款。
