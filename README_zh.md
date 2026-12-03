# FastWAM-22D

[English](./README.md) | [中文](./README_zh.md)

面向 DexJoCo 灵巧操作的联合后训练，在 FastWAM 基础上引入 **6D 机械臂与 16D 灵巧手动作专家**，支持 **22D 动作**和 **23D 本体状态**。由 [Baqiao Deng](https://github.com/MERCYAI) 维护。

## 主要功能

- 支持六个 DexJoCo 任务、主视角/腕部双相机和 LeRobot v3 数据。
- 独立的 Video、Arm、Hand 专家及选择性预训练权重迁移。
- 视频与动作联合训练，冻结 VAE 并使用预计算文本嵌入。
- TensorBoard 监控、训练状态恢复及 WebSocket 推理接口。

## 当前状态

已完成一次 20 步联合后训练验证，尚未验证策略收敛或完整任务成功率。现有 ZeRO-3 检查点仍需完成导出适配后才能用于推理服务。

## 使用说明

数据集和预训练权重需单独准备，详细步骤见：

- [训练指南与实验记录](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md)
- [任务配置](./configs/task/dexjoco_joint_2cam224_1e-4.yaml)
- [推理对接说明](./docs/dexjoco_22d_porting/06_inference_integration.md)
- [开发文档](./docs/dexjoco_22d_porting/)

## 致谢

本项目基于 [FastWAM](https://github.com/yuantianyuan01/FastWAM)、Wan 和 DexJoCo，部分评测工具继承自 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)。请保留原作者署名，并引用 [FastWAM 论文](https://arxiv.org/abs/2603.16666)。原始 [LICENSE](./LICENSE) 和第三方声明保持不变。
