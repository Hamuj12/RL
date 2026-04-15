"""Unit tests for the image-space next-best-view environment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import env.nbv_env as nbv_env


REQUIRED_INFO_KEYS = {
    "image_id",
    "step_index",
    "action_name",
    "crop_state",
    "crop_xyxy_full",
    "num_gt_boxes_crop",
    "num_pred_boxes",
    "best_iou",
    "top_score",
    "crop_area",
    "cumulative_processed_area",
    "normalized_cumulative_processed_area",
    "detector_calls",
    "reward",
    "terminated",
    "truncated",
}


class FakeDetector:
    """Simple deterministic detector used to test env wiring without a real model."""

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
        self.predict_calls = 0

    def predict_image(self, image: Image.Image) -> dict[str, np.ndarray]:
        self.predict_calls += 1
        width, height = image.size
        image_array = np.asarray(image, dtype=np.float32)
        brightness = float(image_array.mean() / 255.0)
        inset = 0.22 + (0.08 * brightness)

        x1 = width * inset
        y1 = height * inset
        x2 = width * (1.0 - inset)
        y2 = height * (1.0 - inset)

        return {
            "boxes_xyxy": np.array([[x1, y1, x2, y2]], dtype=np.float32),
            "scores": np.array([max(self.conf_threshold, min(0.95, brightness))], dtype=np.float32),
            "classes": np.array([0], dtype=np.int64),
        }


class CallTrackingDetector:
    """Detector whose outputs change per call so duplicate inference is easy to spot."""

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
        self.predict_calls = 0

    def predict_image(self, image: Image.Image) -> dict[str, np.ndarray]:
        self.predict_calls += 1
        width, height = image.size
        inset = 12.0 + (4.0 * self.predict_calls)

        return {
            "boxes_xyxy": np.array(
                [[inset, inset, width - inset, height - inset]],
                dtype=np.float32,
            ),
            "scores": np.array([0.2 + (0.1 * self.predict_calls)], dtype=np.float32),
            "classes": np.array([0], dtype=np.int64),
        }


@pytest.fixture()
def synthetic_dataset_root(tmp_path: Path) -> Path:
    dataset_root = tmp_path / "synthetic_dataset"
    images_dir = dataset_root / "images" / "train"
    labels_dir = dataset_root / "labels" / "train"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    width = 80
    height = 80
    x_gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    y_gradient = np.tile(np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1), (1, width))
    blue_channel = np.full((height, width), 96, dtype=np.uint8)
    image_array = np.stack([x_gradient, y_gradient, blue_channel], axis=-1)

    image = Image.fromarray(image_array)
    image.save(images_dir / "sample_000.png")
    (labels_dir / "sample_000.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    return dataset_root


@pytest.fixture()
def env_factory(monkeypatch: pytest.MonkeyPatch, synthetic_dataset_root: Path):
    monkeypatch.setattr(nbv_env, "FrozenDetector", FakeDetector)

    def _build_env(**overrides: object) -> nbv_env.ImageSpaceNBVEnv:
        kwargs = {
            "dataset_root": synthetic_dataset_root,
            "split": "train",
            "model_path": "fake_detector.pt",
            "max_steps": 3,
            "output_size": (64, 64),
            "lambda_cost": 0.1,
            "seed": 7,
        }
        kwargs.update(overrides)
        env = nbv_env.ImageSpaceNBVEnv(**kwargs)
        return env

    return _build_env


def test_reset_returns_observation_and_info(env_factory) -> None:
    env = env_factory()
    try:
        observation, info = env.reset(options={"index": 0})
    finally:
        env.close()

    assert isinstance(observation, np.ndarray)
    assert observation.ndim == 1
    assert observation.shape == (nbv_env.ImageSpaceNBVEnv.OBSERVATION_SIZE,)
    assert observation.dtype == np.float32
    assert REQUIRED_INFO_KEYS.issubset(info.keys())
    assert info["step_index"] == 0
    assert info["action_name"] == "reset"
    assert np.isclose(info["crop_area"], 1.0)
    assert np.isclose(info["cumulative_processed_area"], info["crop_area"])
    assert info["detector_calls"] == 1


def test_step_returns_gym_like_tuple_types(env_factory) -> None:
    env = env_factory()
    try:
        env.reset(options={"index": 0})
        observation, reward, terminated, truncated, info = env.step("zoom_in")
    finally:
        env.close()

    assert isinstance(observation, np.ndarray)
    assert observation.ndim == 1
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    assert REQUIRED_INFO_KEYS.issubset(info.keys())
    assert info["action_name"] == "zoom_in"


def test_stop_action_sets_terminated_true(env_factory) -> None:
    env = env_factory()
    try:
        env.reset(options={"index": 0})
        _, _, terminated, truncated, info = env.step("stop")
    finally:
        env.close()

    assert terminated is True
    assert truncated is False
    assert info["terminated"] is True
    assert info["action_name"] == "stop"


def test_stop_action_preserves_current_observation_and_budget(env_factory) -> None:
    env = env_factory()
    try:
        observation, info = env.reset(options={"index": 0})
        render_dict = env.render()
        stop_observation, reward, terminated, truncated, stop_info = env.step("stop")
        stop_render = env.render()
    finally:
        env.close()

    assert terminated is True
    assert truncated is False
    assert reward == pytest.approx(0.0)
    np.testing.assert_allclose(stop_observation, observation)
    assert stop_info["step_index"] == 1
    assert stop_info["detector_calls"] == info["detector_calls"]
    assert stop_info["best_iou"] == pytest.approx(info["best_iou"])
    assert stop_info["top_score"] == pytest.approx(info["top_score"])
    assert stop_info["crop_area"] == pytest.approx(info["crop_area"])
    assert stop_info["cumulative_processed_area"] == pytest.approx(
        info["cumulative_processed_area"]
    )
    assert stop_info["normalized_cumulative_processed_area"] == pytest.approx(
        info["normalized_cumulative_processed_area"]
    )
    assert stop_info["crop_xyxy_full"] == info["crop_xyxy_full"]
    np.testing.assert_allclose(stop_render["crop_image"], render_dict["crop_image"])
    np.testing.assert_allclose(
        stop_render["pred_boxes_xyxy_crop"],
        render_dict["pred_boxes_xyxy_crop"],
    )
    np.testing.assert_allclose(stop_render["pred_scores"], render_dict["pred_scores"])


def test_stop_action_does_not_rerun_detector_or_recompute_metrics(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_dataset_root: Path,
) -> None:
    monkeypatch.setattr(nbv_env, "FrozenDetector", CallTrackingDetector)
    env = nbv_env.ImageSpaceNBVEnv(
        dataset_root=synthetic_dataset_root,
        split="train",
        model_path="fake_detector.pt",
        max_steps=3,
        output_size=(64, 64),
        lambda_cost=0.1,
        seed=7,
    )
    try:
        observation, info = env.reset(options={"index": 0})
        assert env.detector.predict_calls == 1

        stop_observation, _, terminated, truncated, stop_info = env.step("stop")
    finally:
        env.close()

    assert terminated is True
    assert truncated is False
    assert env.detector.predict_calls == 1
    np.testing.assert_allclose(stop_observation, observation)
    assert stop_info["detector_calls"] == 1
    assert stop_info["best_iou"] == pytest.approx(info["best_iou"])
    assert stop_info["top_score"] == pytest.approx(info["top_score"])


def test_max_steps_causes_truncation(env_factory) -> None:
    env = env_factory(max_steps=1)
    try:
        env.reset(options={"index": 0})
        _, _, terminated, truncated, info = env.step("stay")
    finally:
        env.close()

    assert terminated is False
    assert truncated is True
    assert info["truncated"] is True
    assert info["step_index"] == 1


def test_cumulative_processed_area_is_monotonic(env_factory) -> None:
    env = env_factory()
    try:
        _, reset_info = env.reset(options={"index": 0})
        _, _, _, _, step_one_info = env.step("zoom_in")
        _, _, _, _, step_two_info = env.step("right")
    finally:
        env.close()

    values = [
        reset_info["cumulative_processed_area"],
        step_one_info["cumulative_processed_area"],
        step_two_info["cumulative_processed_area"],
    ]
    assert values == sorted(values)
    assert all(value >= 0.0 for value in values)


def test_render_returns_plot_ready_dictionary(env_factory) -> None:
    env = env_factory()
    try:
        env.reset(options={"index": 0})
        render_dict = env.render()
    finally:
        env.close()

    assert render_dict["crop_image"].shape == (64, 64, 3)
    assert render_dict["gt_boxes_xyxy_crop"].shape[1] == 4
    assert render_dict["pred_boxes_xyxy_crop"].shape[1] == 4
    assert "cumulative_processed_area" in render_dict
    assert "normalized_cumulative_processed_area" in render_dict
    assert render_dict["detector_calls"] == 1


def test_short_episode_runs_without_crashing(env_factory) -> None:
    env = env_factory(max_steps=5)
    try:
        observation, info = env.reset(options={"index": 0})
        assert observation.shape == (nbv_env.ImageSpaceNBVEnv.OBSERVATION_SIZE,)
        assert REQUIRED_INFO_KEYS.issubset(info.keys())

        action_sequence = ["zoom_in", "right", "down", "stop"]
        final_terminated = False
        final_truncated = False
        for action_name in action_sequence:
            observation, reward, terminated, truncated, step_info = env.step(action_name)
            render_dict = env.render()

            assert observation.shape == (nbv_env.ImageSpaceNBVEnv.OBSERVATION_SIZE,)
            assert isinstance(reward, float)
            assert REQUIRED_INFO_KEYS.issubset(step_info.keys())
            assert render_dict["crop_image"].ndim == 3

            final_terminated = terminated
            final_truncated = truncated
            if terminated or truncated:
                break
    finally:
        env.close()

    assert final_terminated or final_truncated


def test_current_positive_delta_reward_clips_negative_iou_change(env_factory) -> None:
    env = env_factory(reward_mode=nbv_env.REWARD_MODE_CURRENT_POSITIVE_DELTA)
    try:
        env.reset(options={"index": 0})
        env._current_evaluation = replace(env._current_evaluation, best_iou=0.60)
        next_evaluation = replace(env._current_evaluation, best_iou=0.35, crop_area=0.25)
        env._evaluate_crop = lambda crop_state: next_evaluation
        _, reward, _, _, _ = env.step("zoom_in")
    finally:
        env.close()

    assert reward == pytest.approx(-(0.1 * 0.25))


def test_signed_delta_reward_penalizes_iou_regression(env_factory) -> None:
    env = env_factory(reward_mode=nbv_env.REWARD_MODE_SIGNED_DELTA)
    try:
        env.reset(options={"index": 0})
        env._current_evaluation = replace(env._current_evaluation, best_iou=0.60)
        next_evaluation = replace(env._current_evaluation, best_iou=0.35, crop_area=0.25)
        env._evaluate_crop = lambda crop_state: next_evaluation
        _, reward, _, _, _ = env.step("zoom_in")
    finally:
        env.close()

    assert reward == pytest.approx((0.35 - 0.60) - (0.1 * 0.25))


def test_stop_bonus_reward_variant_rewards_useful_stop(env_factory) -> None:
    env = env_factory(
        reward_mode=nbv_env.REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
        stop_iou_threshold=0.8,
        stop_bonus=0.05,
    )
    try:
        env.reset(options={"index": 0})
        env._current_evaluation.best_iou = 0.82
        _, reward, terminated, truncated, info = env.step("stop")
    finally:
        env.close()

    assert terminated is True
    assert truncated is False
    assert info["reward_mode"] == nbv_env.REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS
    assert reward == pytest.approx(0.05)


def test_invalid_reward_mode_raises_value_error(env_factory) -> None:
    with pytest.raises(ValueError, match="reward_mode"):
        env_factory(reward_mode="not_a_real_reward")
