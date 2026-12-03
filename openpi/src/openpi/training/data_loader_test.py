import dataclasses
import pathlib
from typing import ClassVar

import jax
import numpy as np

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


class _MockLeRobotMetadata:
    def __init__(self, repo_id, root):
        del repo_id
        self.root = pathlib.Path(root)
        self.fps = 30
        self.tasks = {0: f"prompt for {self.root.name}"}
        front_key = "observation.images.ego_right" if self.root.name == "click_mouse" else "observation.images.front"
        self.features = {
            front_key: {"dtype": "video"},
            "observation.images.wrist": {"dtype": "video"},
        }


class _MockLeRobotDataset:
    _lengths: ClassVar[dict[str, int]] = {"click_mouse": 2, "fold_glasses": 5}

    def __init__(self, repo_id, root, delta_timestamps):
        del repo_id
        self.root = pathlib.Path(root)
        self.action_horizon = len(delta_timestamps["action"])

    def __len__(self):
        return self._lengths[self.root.name]

    def __getitem__(self, index):
        del index
        front_key = "observation.images.ego_right" if self.root.name == "click_mouse" else "observation.images.front"
        return {
            front_key: np.zeros((3, 8, 8), dtype=np.float32),
            "observation.images.wrist": np.zeros((3, 8, 8), dtype=np.float32),
            "observation.state": np.zeros(23, dtype=np.float32),
            "action": np.zeros((self.action_horizon, 22), dtype=np.float32),
            "task_index": np.asarray(0),
            "task": f"prompt for {self.root.name}",
        }


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_create_multi_task_dataset_remaps_camera_and_preserves_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", _MockLeRobotMetadata)
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", _MockLeRobotDataset)
    roots = (tmp_path / "click_mouse", tmp_path / "fold_glasses")
    data_config = _config.DataConfig(
        repo_id="local_repo",
        lerobot_dataset_roots=roots,
        lerobot_key_aliases=(("observation.images.ego_right", "observation.images.front"),),
        task_balanced_sampling=True,
        action_sequence_keys=("action",),
        prompt_from_task=True,
    )

    dataset = _data_loader.create_torch_dataset(
        data_config,
        action_horizon=30,
        model_config=pi0_config.Pi0Config(pi05=True),
    )

    assert isinstance(dataset, _data_loader.MultiTaskDataset)
    assert dataset.task_lengths == (2, 5)
    click_sample = dataset[0]
    fold_sample = dataset[2]
    assert "observation.images.front" in click_sample
    assert "observation.images.ego_right" not in click_sample
    assert click_sample["task"] == click_sample["prompt"] == "prompt for click_mouse"
    assert fold_sample["task"] == fold_sample["prompt"] == "prompt for fold_glasses"
    assert click_sample["action"].shape == (30, 22)
    assert click_sample["observation.state"].shape == (23,)


def test_single_task_dataset_behavior_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", _MockLeRobotMetadata)
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", _MockLeRobotDataset)
    data_config = _config.DataConfig(
        repo_id="local_repo",
        root=tmp_path / "click_mouse",
        action_sequence_keys=("action",),
        prompt_from_task=True,
    )

    dataset = _data_loader.create_torch_dataset(
        data_config,
        action_horizon=4,
        model_config=pi0_config.Pi0Config(pi05=True),
    )
    sample = dataset[0]

    assert not isinstance(dataset, _data_loader.MultiTaskDataset)
    assert "observation.images.ego_right" in sample
    assert "observation.images.front" not in sample
    assert sample["prompt"] == "prompt for click_mouse"


def test_task_balanced_sampler_is_independent_of_task_length():
    task_lengths = (1_000, 2_000, 3_000, 4_000, 5_000, 6_000)
    sampler = _data_loader.TaskBalancedSampler(task_lengths, seed=7)
    indices = np.fromiter(sampler, dtype=np.int64)
    task_indices = np.searchsorted(np.cumsum(task_lengths), indices, side="right")
    proportions = np.bincount(task_indices, minlength=len(task_lengths)) / len(indices)

    assert np.allclose(proportions, 1 / len(task_lengths), atol=0.01), proportions


def test_task_balanced_sampler_uses_distinct_distributed_epoch_seeds():
    rank_zero = _data_loader.TaskBalancedSampler((100, 100), num_replicas=2, rank=0, seed=7)
    rank_one = _data_loader.TaskBalancedSampler((100, 100), num_replicas=2, rank=1, seed=7)

    first_rank_one_epoch = list(rank_one)
    _ = list(rank_zero)
    second_rank_zero_epoch = list(rank_zero)

    assert second_rank_zero_epoch != first_rank_one_epoch


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
