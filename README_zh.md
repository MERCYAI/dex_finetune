# FastWAM-22D

**面向 DexJoCo 灵巧操作的联合后训练。**

[English](./README.md) | [中文](./README_zh.md)

FastWAM-22D 将 [FastWAM](https://github.com/yuantianyuan01/FastWAM) 适配到单臂灵巧操作，采用独立的 **6D 机械臂动作专家和 16D 灵巧手动作专家**，支持 **22D 动作空间**与 **23D 本体状态**。项目覆盖数据处理、预训练权重迁移、视频与动作联合训练、训练监控及 WebSocket 推理接口。

适配工作在 `fastwam22d-train` 分支中开发；`main` 包含该实现及实验记录。本仓库主要介绍由 [Baqiao Deng](https://github.com/MERCYAI) 维护的 DexJoCo 适配工作，基础模型和代码的贡献归原 FastWAM 作者所有。

## 本项目的新增内容

- **DexJoCo LeRobot v3 数据接入：**覆盖六个任务、主视角与腕部相机，并仅使用训练集计算带版本信息的归一化统计量。
- **Video / Arm / Hand 专家：**Arm 和 Hand 读取视觉上下文并相互交互，Video 不读取动作。Arm/Hand 的预测先组成完整的 22D 动作片段，再计算损失并执行扩散调度。
- **选择性权重迁移：**复用预训练 Video 和 Action 主干，将原 Action 主干显式复制到 Hand，并单独初始化新的投影层与 23D 本体状态编码器。
- **联合后训练：**使用三个优化器参数组训练 Video、Arm、Hand 及新增动作/状态层。VAE 保持冻结；文本嵌入预先计算，T5 不进入训练计算图。
- **监控与恢复：**记录训练/验证损失、机械臂/灵巧手诊断指标、学习率、梯度范数和损失摘要，并保存可恢复的训练状态。
- **推理协议：**WebSocket 服务返回反归一化后的 22D 动作片段，并严格检查相机、状态、统计量及 checkpoint 的接口约定。

## 观测与动作约定

| 组成 | 表示 |
| --- | --- |
| 图像 | `primary` 和 `wrist`，各缩放至 224 × 224 后水平拼接 |
| 本体状态 | 23D：TCP 位置（3）+ `wxyz` 四元数（4）+ Allegro 关节位置（16）|
| 预测动作 | 22D：绝对 TCP 位置（3）+ 旋转向量（3）+ Allegro 关节目标（16）|
| Arm / Hand 专家 | 6D / 16D；灵巧手不是单一标量夹爪通道 |
| 动作片段 | 默认长度为 32 |
| 仿真器控制指令 | 客户端将预测的旋转向量转换为 `wxyz` 四元数后，组成 23D 指令 |

任务包括：`water_plant`、`hammer_nail`、`click_mouse`、`pick_bucket`、`pinch_tongs` 和 `fold_glasses`。单位、关节顺序及仿真器对接细节见[数据与控制约定](./docs/dexjoco_22d_porting/00_audit_and_contract.md)。

## 已记录的验证状态

已提交的[训练记录](./docs/dexjoco_22d_porting/07_tensorboard_and_training.md) 描述了一次 **20 个优化器更新步的联合后训练**，使用 4 张 GPU、DeepSpeed ZeRO-3、bf16 和全局 batch size 4。`rand_obj` 数据划分包含 540 个训练 episodes 和 60 个验证 episodes；验证 episodes 不参与归一化统计量计算。

| 检查项 | 已记录的结果 |
| --- | --- |
| 训练损失 | 总损失从第 1 步的 16.6813 降至第 20 步的 1.0431 |
| 训练监控 | 25 个 TensorBoard 标量标签；记录的损失和梯度均为有限值 |
| Checkpoint | 保存了最终第 20 步的 ZeRO-3 训练状态；并非验证集最优 checkpoint |
| 推理冒烟检查 | 小规模模型的 CPU/WebSocket 检查，以及 `water_plant` 的 reset 和两步仿真 |
| 完整任务评测 | 尚未评测六任务成功率及 `rand_full` 泛化能力 |

**这次 20 步运行验证了训练流程能够工作，不代表策略已经收敛或已实现灵巧操作任务成功。** 损失仍在下降。上述结果来自已提交的实验记录，并非为编写本 README 而重新运行的训练。

## 环境准备与后训练

请在 Linux CUDA 机器的仓库根目录运行。六个 DexJoCo LeRobot v3 任务目录和上游预训练权重需要单独准备。本仓库不包含数据集、缓存、checkpoint 或训练日志。已有的 4 GPU 运行记录不能用于确定任意硬件上的最低显存要求。

### 1. 环境与预训练权重

```bash
git clone https://github.com/MERCYAI/FastWAM-22d.git
cd FastWAM-22d
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

模型配置使用 `Wan-AI/Wan2.2-TI2V-5B` 及 Wan 文本编码器/tokenizer。已记录的迁移从 [FastWAM](https://huggingface.co/yuanty/fastwam) 发布的 `libero_uncond_2cam224.pt` 开始，请在下文设置其本地路径。选择性加载器迁移兼容的主干权重，不会把原 7D 输出头直接当作 22D 输出头使用。

### 2. 仅用训练集计算统计量并预生成文本缓存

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

数据根目录下必须包含上述六个任务目录。正式训练或推理服务不能使用限制 episode 数量后生成的冒烟检查统计量。统计量与数据集采用相同的 seed 42、逐任务 90/10 划分。

### 3. 短程联合后训练

下列命令对应已记录的 **20 步工程检查**，本地路径可自行配置；它不是已经证实能够收敛的完整训练方案。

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

`NCCL_CUMEM_HOST_ENABLE=0` 用于解决已记录训练节点上的共享内存问题，并非所有硬件上的通用要求。三个学习率分别为：新增层 `1e-4`、Arm/Hand 主干 `5e-5`、Video `1e-5`。仍有约 7.04B 参数参与训练。

使用 `resume=/path/to/checkpoints/state/step_XXXXXX` 恢复训练，并保持模型、数据和统计量约定一致；要从第 20 步继续训练，需增大 `max_steps`。保存/恢复的数值一致性检查基于小规模 CPU 模型，尚无单独成功完成全尺寸模型多 GPU 恢复训练的记录。

### 4. 训练监控

```bash
python scripts/launch_dexjoco_tensorboard.py \
  --logdir "$RUN_DIR/tensorboard" --host 127.0.0.1 --port 6006

python scripts/summarize_dexjoco_training.py \
  --logdir "$RUN_DIR/tensorboard" \
  --output-json "$RUN_DIR/convergence.json" \
  --output-markdown "$RUN_DIR/convergence.md" \
  --window 5 --min-points 15
```

## 推理状态

[`scripts/serve_dexjoco.py`](./scripts/serve_dexjoco.py) 接收带版本信息的 checkpoint 状态目录、正式 DexJoCo 统计量及匹配的文本缓存，返回 `[horizon, 22]` 动作片段。仿真器适配器将机械臂的 6D 位姿转换为使用四元数的 7D 指令；该客户端位于另行适配的 DexJoCo 仓库中。

**当前加载器要求 checkpoint manifest 中恰好列出一个 `pytorch_model*.bin`。已记录的第 20 步 checkpoint 包含 ZeRO-3 分片，不能直接由这个服务加载。** 合并权重导出和完整策略评测仍待完成。双动作专家模型禁用了原单动作专家的 KV-cache 路径。详见[推理记录](./docs/dexjoco_22d_porting/06_inference_integration.md)和[验证记录](./docs/dexjoco_22d_porting/smoke_test_ledger.md)。

## 代码入口

| 模块 | 入口 |
| --- | --- |
| 任务 | [`configs/task/dexjoco_joint_2cam224_1e-4.yaml`](./configs/task/dexjoco_joint_2cam224_1e-4.yaml) |
| 数据 / 模型 | [`configs/data/dexjoco_6task_2cam.yaml`](./configs/data/dexjoco_6task_2cam.yaml), [`configs/model/dexjoco_dual_action.yaml`](./configs/model/dexjoco_dual_action.yaml) |
| 训练 | [`scripts/train.py`](./scripts/train.py), [`src/fastwam/runtime.py`](./src/fastwam/runtime.py), [`src/fastwam/trainer.py`](./src/fastwam/trainer.py) |
| 统计量 | [`scripts/compute_dexjoco_stats.py`](./scripts/compute_dexjoco_stats.py) |
| 推理 | [`scripts/serve_dexjoco.py`](./scripts/serve_dexjoco.py), [`src/fastwam/inference/dexjoco_policy.py`](./src/fastwam/inference/dexjoco_policy.py) |
| 检查脚本 | `scripts/smoke_test_dexjoco_*.py` |
| 设计 / 实验证据 | [`docs/dexjoco_22d_porting/`](./docs/dexjoco_22d_porting/) |

继承自上游的 LIBERO/RoboTwin 工具仍然保留，以维持上游兼容性；本首页聚焦 DexJoCo 后训练工作。

## 致谢与许可证

本项目基于 [FastWAM](https://github.com/yuantianyuan01/FastWAM)、Wan 以及 DexJoCo 数据集/仿真器构建。继承的 RoboTwin 评测代码来自 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)。各项原始工作的贡献归原作者所有，现有 [LICENSE](./LICENSE) 和第三方声明均予以保留。

使用 FastWAM 的方法或预训练模型时，请引用原始 FastWAM 论文：

```bibtex
@article{yuan2026fastwam,
  title={Fast-WAM: Do World Action Models Need Test-time Future Imagination?},
  author={Tianyuan Yuan and Zibin Dong and Yicheng Liu and Hang Zhao},
  journal={arXiv preprint arXiv:2603.16666},
  year={2026},
  url={https://arxiv.org/abs/2603.16666}
}
```
