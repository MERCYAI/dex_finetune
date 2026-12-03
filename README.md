# FastWAM-22D

**Joint post-training for DexJoCo dexterous manipulation.**

[English](./README.md) | [中文](./README_zh.md)

FastWAM-22D adapts [FastWAM](https://github.com/yuantianyuan01/FastWAM) to single-arm dexterous manipulation with separate **6D arm and 16D hand action experts**, a **22D action space**, and **23D proprioception**. It covers data processing, pretrained-weight transfer, joint video/action training, monitoring, and a WebSocket inference interface.

The adaptation was developed on `fastwam22d-train`; `main` includes that implementation and its experiment records. This repository focuses on the DexJoCo adaptation maintained by [Baqiao Deng](https://github.com/MERCYAI). The original FastWAM authors retain credit for the base model and code.

## What this project adds

- **DexJoCo LeRobot v3 data:** six tasks, primary/wrist cameras, and versioned normalization statistics computed from the training split only.
- **Video / Arm / Hand experts:** Arm and Hand read visual context and interact with each other; Video does not read actions. Arm/Hand predictions form a complete 22D action chunk before the loss and diffusion scheduler.
- **Selective checkpoint transfer:** reuse the pretrained Video and Action backbones, explicitly copy the old Action backbone to Hand, and separately initialize the new projections and 23D proprio encoder.
- **Joint post-training:** train Video, Arm, Hand, and new action/state layers with three optimizer groups. VAE stays frozen; text embeddings are precomputed so T5 is outside the training graph.
- **Monitoring and recovery:** train/validation losses, arm/hand diagnostics, learning rates, gradient norms, loss summaries, and resumable training state.
- **Inference protocol:** a WebSocket server for denormalized 22D action chunks with strict camera, state, statistics, and checkpoint-contract checks.

## Observation and action contract

| Component | Representation |
| --- | --- |
| Images | `primary` and `wrist`, each resized to 224 × 224 and concatenated horizontally |
| Proprioception | 23D: TCP position (3) + quaternion `wxyz` (4) + Allegro joint positions (16) |
| Predicted action | 22D: absolute TCP position (3) + rotation vector (3) + Allegro joint targets (16) |
| Arm / Hand experts | 6D / 16D; the hand is not a scalar gripper channel |
| Action chunk | Default horizon: 32 |
| Simulator command | 23D after converting the predicted rotation vector to quaternion `wxyz` in the client |

Tasks: `water_plant`, `hammer_nail`, `click_mouse`, `pick_bucket`, `pinch_tongs`, and `fold_glasses`. See the [data and control contract](./docs/dexjoco_22d_porting/00_audit_and_contract.md) for units, joint order, and simulator integration.

## Recorded validation status

The committed [training record](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md) describes a **20-optimizer-step joint post-training run** using 4 GPUs, DeepSpeed ZeRO-3, bf16, and global batch size 4. The `rand_obj` data split contains 540 training episodes and 60 validation episodes; validation episodes do not contribute to normalization statistics.

| Check | Recorded result |
| --- | --- |
| Training loss | Total loss decreased from 16.6813 at step 1 to 1.0431 at step 20 |
| Monitoring | 25 TensorBoard scalar tags; recorded losses and gradients were finite |
| Checkpoint | Final step-20 ZeRO-3 training state saved; not a best-validation checkpoint |
| Inference smoke | Tiny-model CPU/WebSocket checks and a `water_plant` reset plus two simulator steps |
| Full task evaluation | Six-task success rates and `rand_full` generalization have not been evaluated |

**The 20-step run validates the training pipeline; it does not establish policy convergence or dexterous-manipulation success.** Loss was still decreasing. These results come from the committed experiment records, not a new training run performed for this README.

## Setup and post-training

Run from the repository root on a Linux CUDA machine. Prepare the six DexJoCo LeRobot v3 task directories and upstream pretrained weights separately. Datasets, caches, checkpoints, and training logs are not bundled here. The recorded 4-GPU run does not establish a minimum VRAM requirement for arbitrary hardware.

### 1. Environment and pretrained weights

```bash
git clone https://github.com/MERCYAI/FastWAM-22d.git
cd FastWAM-22d
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The model configuration uses `Wan-AI/Wan2.2-TI2V-5B` and the Wan text encoder/tokenizer. The recorded transfer starts from `libero_uncond_2cam224.pt` released by [FastWAM](https://huggingface.co/yuanty/fastwam). Set its local path below. The selective loader transfers compatible backbones; the original 7D head is not reused as a 22D head.

### 2. Training-only statistics and text cache

```bash
export DEXJOCO_LEROBOT_ROOT=/path/to/dexjoco
export PRETRAINED_CKPT=/path/to/libero_uncond_2cam224.pt
export RUN_DIR="$PWD/runs/dexjoco_22d"
mkdir -p "$RUN_DIR"

python scripts/compute_dexjoco_stats.py \
  --data-root "$DEXJOCO_LEROBOT_ROOT" \
  --output "$RUN_DIR/dataset_stats.json" \
  --split train --split-seed 42 --val-set-proportion 0.1 --action-horizon 32

python scripts/precompute_text_embeds.py \
  task=dexjoco_joint_2cam224_1e-4 \
  data.train.text_embedding_cache_dir="$RUN_DIR/text_embeds_cache/dexjoco"
```

The data root must contain the six task directories listed above. Do not use episode-limited smoke statistics for production training or serving. Statistics and datasets share the seed-42 per-task 90/10 split.

### 3. Short joint post-training run

This follows the recorded **20-step engineering check**, using configurable local paths. It is not a full recipe proven to converge.

```bash
NCCL_CUMEM_HOST_ENABLE=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch \
  --config_file scripts/accelerate_configs/accelerate_zero3_ds.yaml \
  --num_processes 4 --main_process_port 29575 \
  scripts/train.py \
  task=dexjoco_joint_2cam224_1e-4 \
  output_dir="$RUN_DIR" \
  model.selective_checkpoint_path="$PRETRAINED_CKPT" \
  data.train.pretrained_norm_stats="$RUN_DIR/dataset_stats.json" \
  data.train.text_embedding_cache_dir="$RUN_DIR/text_embeds_cache/dexjoco" \
  batch_size=1 num_workers=2 max_steps=20 log_every=1 eval_every=5 save_every=0 \
  gradient_accumulation_steps=1 mixed_precision=bf16 tensorboard.flush_every=5
```

`NCCL_CUMEM_HOST_ENABLE=0` addressed a shared-memory issue on the recorded training node; it is not a universal hardware requirement. The three learning rates are `1e-4` for new layers, `5e-5` for Arm/Hand backbones, and `1e-5` for Video. Approximately 7.04B parameters remain trainable.

Resume with `resume=/path/to/checkpoints/state/step_XXXXXX` and the matching model/data/statistics contract; increase `max_steps` to continue beyond step 20. Save/resume numerical checks were performed with a tiny CPU model. A separate successful full-model multi-GPU resume is not recorded.

### 4. Monitor training

```bash
python scripts/launch_dexjoco_tensorboard.py \
  --logdir "$RUN_DIR/tensorboard" --host 127.0.0.1 --port 6006

python scripts/summarize_dexjoco_training.py \
  --logdir "$RUN_DIR/tensorboard" \
  --output-json "$RUN_DIR/convergence.json" \
  --output-markdown "$RUN_DIR/convergence.md" \
  --window 5 --min-points 15
```

## Inference status

[`scripts/serve_dexjoco.py`](./scripts/serve_dexjoco.py) accepts a versioned checkpoint-state directory, production DexJoCo statistics, and a matching text cache, then returns `[horizon, 22]` action chunks. The simulator adapter converts the 6D arm pose to a 7D quaternion command; that client lives in the separately adapted DexJoCo repository.

**The current loader requires exactly one `pytorch_model*.bin` listed in the checkpoint manifest. The recorded step-20 checkpoint contains ZeRO-3 shards and is not directly loadable by this server.** Consolidated export and full-policy evaluation remain to be completed. The legacy single-action KV-cache path is disabled for the dual-action model. See the [inference record](./docs/dexjoco_22d_porting/06_inference_integration.md) and [validation ledger](./docs/dexjoco_22d_porting/smoke_test_ledger.md).

## Code map

| Area | Entry point |
| --- | --- |
| Task | [`configs/task/dexjoco_joint_2cam224_1e-4.yaml`](./configs/task/dexjoco_joint_2cam224_1e-4.yaml) |
| Data / model | [`configs/data/dexjoco_6task_2cam.yaml`](./configs/data/dexjoco_6task_2cam.yaml), [`configs/model/dexjoco_dual_action.yaml`](./configs/model/dexjoco_dual_action.yaml) |
| Training | [`scripts/train.py`](./scripts/train.py), [`src/fastwam/runtime.py`](./src/fastwam/runtime.py), [`src/fastwam/trainer.py`](./src/fastwam/trainer.py) |
| Statistics | [`scripts/compute_dexjoco_stats.py`](./scripts/compute_dexjoco_stats.py) |
| Inference | [`scripts/serve_dexjoco.py`](./scripts/serve_dexjoco.py), [`src/fastwam/inference/dexjoco_policy.py`](./src/fastwam/inference/dexjoco_policy.py) |
| Checks | `scripts/smoke_test_dexjoco_*.py` |
| Design / experiment evidence | [`docs/dexjoco_22d_porting/`](./docs/dexjoco_22d_porting/) |

Inherited LIBERO/RoboTwin utilities remain for upstream compatibility; this homepage focuses on the DexJoCo post-training work.

## Acknowledgements and license

This project builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM), Wan, and the DexJoCo dataset/simulator. Inherited RoboTwin evaluation code comes from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). The original authors retain credit for their work. The existing [LICENSE](./LICENSE) and third-party notices are preserved.

Please cite the original FastWAM paper when using its method or pretrained model:

```bibtex
@article{yuan2026fastwam,
  title={Fast-WAM: Do World Action Models Need Test-time Future Imagination?},
  author={Tianyuan Yuan and Zibin Dong and Yicheng Liu and Hang Zhao},
  journal={arXiv preprint arXiv:2603.16666},
  year={2026},
  url={https://arxiv.org/abs/2603.16666}
}
```
