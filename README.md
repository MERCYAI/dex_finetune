# FastWAM-22D

[English](./README.md) | [中文](./README_zh.md)

Joint post-training for DexJoCo dexterous manipulation, adapting FastWAM with **6D arm and 16D hand action experts**, **22D actions**, and **23D proprioception**. Maintained by [Baqiao Deng](https://github.com/MERCYAI).

## Highlights

- Six DexJoCo tasks with primary/wrist cameras and LeRobot v3 data support.
- Separate Video, Arm, and Hand experts with selective pretrained-weight transfer.
- Joint video/action training with a frozen VAE and cached text embeddings.
- TensorBoard monitoring, resumable training state, and a WebSocket inference interface.

## Status

A 20-step joint post-training run has been completed. Policy convergence and full-task success rates have not yet been established. The recorded ZeRO-3 checkpoint still requires export adaptation before use with the inference server.

## Usage

Prepare the DexJoCo dataset and pretrained weights separately. See:

- [Training guide and experiment records](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md)
- [Task configuration](./configs/task/dexjoco_joint_2cam224_1e-4.yaml)
- [Inference integration](./docs/dexjoco_22d_porting/06_inference_integration.md)
- [Development documentation](./docs/dexjoco_22d_porting/)

## Acknowledgements

Built on [FastWAM](https://github.com/yuantianyuan01/FastWAM), Wan, and DexJoCo, with inherited evaluation utilities from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). Please credit the original authors and cite the [FastWAM paper](https://arxiv.org/abs/2603.16666). The original [LICENSE](./LICENSE) and third-party notices are preserved.
