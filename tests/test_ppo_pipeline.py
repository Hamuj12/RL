"""Tests for PPO training helpers, wrappers, and evaluator integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import env.nbv_env as nbv_env
from policies import ppo_train


class FakeDetector:
    """Simple deterministic detector used to test PPO wiring without a real model."""

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        conf_threshold: float = 0.25,
        **_: object,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self.conf_threshold = float(conf_threshold)

    def predict_image(self, image: Image.Image) -> dict[str, np.ndarray]:
        width, height = image.size
        image_array = np.asarray(image, dtype=np.float32)
        brightness = float(image_array.mean() / 255.0)
        inset = 0.16 + (0.10 * brightness)

        x1 = width * inset
        y1 = height * inset
        x2 = width * (1.0 - inset)
        y2 = height * (1.0 - inset)

        return {
            "boxes_xyxy": np.array([[x1, y1, x2, y2]], dtype=np.float32),
            "scores": np.array([max(self.conf_threshold, min(0.97, brightness))], dtype=np.float32),
            "classes": np.array([0], dtype=np.int64),
        }


class FakeMonitor:
    """Pass-through monitor wrapper that also creates a monitor log file."""

    def __init__(self, env: object, filename: str | None = None) -> None:
        self.env = env
        self.filename = filename
        if filename is not None:
            monitor_path = Path(filename)
            monitor_path.parent.mkdir(parents=True, exist_ok=True)
            monitor_path.write_text("# fake monitor log\n", encoding="utf-8")

    def __getattr__(self, name: str) -> object:
        return getattr(self.env, name)

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


class FakeCheckpointCallback:
    """Minimal callback object consumed by the fake PPO trainer."""

    def __init__(self, save_freq: int, save_path: str, name_prefix: str) -> None:
        self.save_freq = int(save_freq)
        self.save_path = Path(save_path)
        self.name_prefix = str(name_prefix)


class FakePPO:
    """Small fake PPO implementation that exercises the training pipeline."""

    def __init__(
        self,
        policy: str,
        env: object,
        *,
        learning_rate: float,
        n_steps: int,
        batch_size: int,
        gamma: float,
        gae_lambda: float,
        clip_range: float,
        ent_coef: float,
        vf_coef: float,
        seed: int,
        verbose: int,
        tensorboard_log: str | None,
        device: str,
    ) -> None:
        self.policy = policy
        self.env = env
        self.learning_rate = float(learning_rate)
        self.n_steps = int(n_steps)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_range = float(clip_range)
        self.ent_coef = float(ent_coef)
        self.vf_coef = float(vf_coef)
        self.seed = int(seed)
        self.verbose = int(verbose)
        self.tensorboard_log = tensorboard_log
        self.device = str(device)

    def learn(
        self,
        *,
        total_timesteps: int,
        callback: FakeCheckpointCallback | None = None,
        progress_bar: bool = False,
    ) -> "FakePPO":
        del progress_bar
        observation, _ = self.env.reset(seed=self.seed, options={"index": 0})
        for step_index in range(min(int(total_timesteps), 12)):
            action, _ = self.predict(observation, deterministic=True)
            observation, _, terminated, truncated, _ = self.env.step(action)
            if terminated or truncated:
                observation, _ = self.env.reset(
                    seed=self.seed + step_index + 1,
                    options={"index": 0},
                )

        if callback is not None:
            callback.save_path.mkdir(parents=True, exist_ok=True)
            (callback.save_path / f"{callback.name_prefix}_12_steps.zip").write_text(
                "fake checkpoint\n",
                encoding="utf-8",
            )
        return self

    def save(self, path: str) -> None:
        save_path = Path(path)
        if save_path.suffix != ".zip":
            save_path = save_path.with_suffix(".zip")
        save_path.write_text("fake model\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "FakePPO":
        model = cls(
            "MlpPolicy",
            env=None,
            learning_rate=3e-4,
            n_steps=8,
            batch_size=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            seed=0,
            verbose=0,
            tensorboard_log=None,
            device=device,
        )
        model.loaded_path = str(path)
        return model

    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        del deterministic
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if obs[7] >= 0.35 or obs[3] <= 0.05:
            return np.array(nbv_env.ImageSpaceNBVEnv.STOP_ACTION_INDEX, dtype=np.int64), None
        return np.array(nbv_env.ImageSpaceNBVEnv.ACTION_TO_INDEX["zoom_in"], dtype=np.int64), None


@pytest.fixture()
def synthetic_dataset_root(tmp_path: Path) -> Path:
    dataset_root = tmp_path / "synthetic_dataset"

    for split_name, blue_values in {"train": (72, 144), "val": (96, 176)}.items():
        images_dir = dataset_root / "images" / split_name
        labels_dir = dataset_root / "labels" / split_name
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)

        width = 96
        height = 96
        for sample_index, blue_value in enumerate(blue_values):
            x_gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
            y_gradient = np.tile(
                np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1),
                (1, width),
            )
            blue_channel = np.full((height, width), blue_value, dtype=np.uint8)
            image_array = np.stack([x_gradient, y_gradient, blue_channel], axis=-1)

            image = Image.fromarray(image_array)
            image.save(images_dir / f"sample_{sample_index:03d}.png")
            (labels_dir / f"sample_{sample_index:03d}.txt").write_text(
                "0 0.5 0.5 0.35 0.35\n",
                encoding="utf-8",
            )

    return dataset_root


@pytest.fixture()
def patched_runtime(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_dataset_root: Path,
) -> dict[str, object]:
    monkeypatch.setattr(nbv_env, "FrozenDetector", FakeDetector)
    monkeypatch.setattr(
        ppo_train,
        "_load_sb3_runtime",
        lambda: {
            "PPO": FakePPO,
            "Monitor": FakeMonitor,
            "CheckpointCallback": FakeCheckpointCallback,
        },
    )
    return {
        "dataset_root": synthetic_dataset_root,
        "split": "train",
        "model_path": "fake_detector.pt",
        "max_steps": 4,
        "output_size": (64, 64),
        "lambda_cost": 0.1,
        "seed": 13,
    }


def test_sb3_wrapper_exposes_expected_spaces(patched_runtime: dict[str, object]) -> None:
    env = ppo_train.SB3ImageSpaceNBVEnv(**patched_runtime)
    try:
        observation, info = env.reset(seed=17, options={"index": 0})
        assert observation.shape == (nbv_env.ImageSpaceNBVEnv.OBSERVATION_SIZE,)
        assert observation.dtype == np.float32
        assert env.action_space.n == len(nbv_env.ImageSpaceNBVEnv.ACTION_NAMES)
        assert env.observation_space.shape == (nbv_env.ImageSpaceNBVEnv.OBSERVATION_SIZE,)
        assert env.observation_space.dtype == np.dtype(np.float32)

        stop_action = nbv_env.ImageSpaceNBVEnv.STOP_ACTION_INDEX
        _, _, terminated, truncated, step_info = env.step(stop_action)
    finally:
        env.close()

    assert terminated is True
    assert truncated is False
    assert info["step_index"] == 0
    assert step_info["action_name"] == "stop"


def test_train_and_evaluate_ppo_pipeline_saves_outputs(
    patched_runtime: dict[str, object],
    synthetic_dataset_root: Path,
    tmp_path: Path,
) -> None:
    train_output_dir = tmp_path / "ppo_train"
    eval_output_dir = tmp_path / "ppo_eval"

    training_result = ppo_train.train_ppo(
        env_kwargs=patched_runtime,
        output_dir=train_output_dir,
        training_config=ppo_train.PPOTrainingConfig(
            total_timesteps=32,
            n_steps=8,
            batch_size=4,
            seed=13,
            verbose=0,
        ),
    )

    assert training_result.model_path == train_output_dir.resolve() / "ppo_model.zip"
    assert training_result.model_path.exists()
    assert training_result.metadata_path.exists()
    assert (training_result.log_dir / "monitor.csv").exists()
    assert any(training_result.checkpoint_dir.glob("*.zip"))

    with training_result.metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["algorithm"] == "PPO"
    assert metadata["training_config"]["total_timesteps"] == 32
    assert metadata["env_kwargs"]["split"] == "train"

    eval_result = ppo_train.evaluate_ppo_checkpoint(
        env_kwargs={
            **patched_runtime,
            "dataset_root": synthetic_dataset_root,
            "split": "valid",
        },
        checkpoint_path=training_result.model_path,
        num_episodes=2,
        fixed_indices=[0, 1],
        seed=19,
        output_dir=eval_output_dir,
        policy_name="ppo_policy",
    )

    assert len(eval_result.episode_results) == 2
    assert eval_result.summary["policy_name"] == "ppo_policy"
    assert eval_result.summary["num_episodes"] == 2
    assert eval_result.summary["mean_steps"] >= 1.0
    assert eval_result.summary["mean_final_best_iou"] >= 0.0
    assert eval_result.summary_path == eval_output_dir.resolve() / "summary.json"
    assert eval_result.episode_results_path == eval_output_dir.resolve() / "episode_results.csv"
    assert eval_result.summary_path.exists()
    assert eval_result.episode_results_path.exists()

