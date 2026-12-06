# Dex Finetune

[English](./README.md) | [中文](./README_zh.md)

**DexJoCo dexterous-hand post-training with FastWAM and π0.5**, supporting **22D actions** and **23D proprioception**. Maintained by [Baqiao Deng](https://github.com/MERCYAI).

## Branches

| Method | Branch | Training guide |
| --- | --- | --- |
| FastWAM-22D | [main](https://github.com/MERCYAI/dex_finetune/tree/main) | [Training and experiment records](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md) |
| π0.5 LoRA | [pi05-finetune](https://github.com/MERCYAI/dex_finetune/tree/pi05-finetune) | [Six-task joint training](https://github.com/MERCYAI/dex_finetune/blob/pi05-finetune/openpi/README.md#six-task-joint-training) |

Install each branch in its **own environment**. Prepare the datasets and pretrained weights separately, then follow the corresponding guide.

Choose the implementation you need below; use separate checkouts and environments if you need both:

```bash
git clone --branch main --single-branch https://github.com/MERCYAI/dex_finetune.git dex_finetune-fastwam
git clone --branch pi05-finetune --single-branch https://github.com/MERCYAI/dex_finetune.git dex_finetune-pi05
```

## FastWAM Highlights

- Six DexJoCo tasks with primary/wrist cameras and LeRobot v3 data support.
- Separate Video, **6D Arm**, and **16D Hand** experts with selective pretrained-weight transfer.
- Joint video/action training with a frozen VAE and cached text embeddings.
- TensorBoard monitoring, resumable training state, and a WebSocket inference interface.

## Status

- **FastWAM:** a 20-step joint post-training run is complete. Convergence and full-task success rates remain unverified; the recorded ZeRO-3 checkpoint requires export adaptation before inference.
- **π0.5:** six-task training code and configuration are included; completed training results and task success rates are not reported.

[FastWAM task configuration](./configs/task/dexjoco_joint_2cam224_1e-4.yaml) · [Inference integration](./docs/dexjoco_22d_porting/06_inference_integration.md) · [Development documentation](./docs/dexjoco_22d_porting/)

## Acknowledgements

Built on [FastWAM](https://github.com/yuantianyuan01/FastWAM), Wan, [DexJoCo](https://dexjoco.github.io/), and [OpenPI](https://github.com/Physical-Intelligence/openpi), with inherited evaluation utilities from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). Please credit the original authors and cite the [FastWAM paper](https://arxiv.org/abs/2603.16666).

The original [LICENSE](./LICENSE) and third-party notices are preserved. Each branch's components retain their respective licenses and terms.
