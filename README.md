# π0.5 Dexterous-Hand Post-Training

[English](./README.md) | [中文](./README_zh.md)

π0.5 LoRA post-training for **DexJoCo dexterous-hand manipulation**, with joint training across **six single-arm tasks**, **22D actions**, and **23D proprioception**. Maintained by [Baqiao Deng](https://github.com/MERCYAI).

## Highlights

- Six-task joint training with front and wrist cameras and language instructions.
- Task-balanced sampling, independent of each dataset's frame count.
- Shared, task-balanced normalization statistics for joint training.
- Camera-key alignment and per-dataset prompt resolution for LeRobot data.

## Usage

Prepare the datasets and π0.5 base weights, then set the local paths in `openpi/config.yaml`. See:

- [Setup and training guide](./openpi/README.md)
- [Six-task joint training](./openpi/README.md#six-task-joint-training)
- [Training configuration](./openpi/src/openpi/training/dexjoco_configs.py)

## Acknowledgements

Built on [DexJoCo](https://dexjoco.github.io/) and [OpenPI](https://github.com/Physical-Intelligence/openpi). This repository adds the six-task data loading and training configuration. The original [LICENSE](./LICENSE) and third-party notices are preserved.
