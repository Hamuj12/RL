"""Tests for baseline policies and the reusable evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import env.nbv_env as nbv_env
from evaluation.baselines import PolicyContext, full_frame_stop, greedy_top_box_policy, random_policy
from evaluation.evaluate_policy import evaluate_policy


class FakeDetector:
    """Simple deterministic detector used to test evaluator wiring."""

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
        inset = 0.18 + (0.12 * brightness)

        x1 = width * inset
        y1 = height * inset
        x2 = width * (1.0 - inset)
        y2 = height * (1.0 - inset)

        return {
            "boxes_xyxy": np.array([[x1, y1, x2, y2]], dtype=np.float32),
            "scores": np.array([max(self.conf_threshold, min(0.98, brightness))], dtype=np.float32),
            "classes": np.array([0], dtype=np.int64),
        }


@pytest.fixture()
def synthetic_dataset_root(tmp_path: Path) -> Path:
    dataset_root = tmp_path / "synthetic_dataset"
    images_dir = dataset_root / "images" / "train"
    labels_dir = dataset_root / "labels" / "train"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    width = 96
    height = 96
    for sample_index, blue_value in enumerate((80, 160), start=0):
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
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

    return dataset_root


@pytest.fixture()
def env_kwargs(monkeypatch: pytest.MonkeyPatch, synthetic_dataset_root: Path) -> dict[str, object]:
    monkeypatch.setattr(nbv_env, "FrozenDetector", FakeDetector)
    return {
        "dataset_root": synthetic_dataset_root,
        "split": "train",
        "model_path": "fake_detector.pt",
        "max_steps": 3,
        "output_size": (64, 64),
        "lambda_cost": 0.1,
        "seed": 5,
    }


def test_full_frame_stop_policy_stops_immediately() -> None:
    policy = full_frame_stop()
    context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info={},
        render=None,
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )

    assert policy.act(context) == "stop"


def test_random_policy_is_reproducible_with_fixed_seed() -> None:
    policy_a = random_policy(seed=123)
    policy_b = random_policy(seed=123)
    context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info={},
        render=None,
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )

    actions_a = [policy_a.act(context) for _ in range(8)]
    actions_b = [policy_b.act(context) for _ in range(8)]

    assert actions_a == actions_b
    assert set(actions_a).issubset(set(nbv_env.ImageSpaceNBVEnv.ACTION_NAMES))


def test_greedy_top_box_policy_zooms_before_panning_from_full_frame() -> None:
    policy = greedy_top_box_policy(center_tolerance=0.10, target_box_area=0.20)
    full_frame_info = {
        "best_iou": 0.3,
        "top_score": 0.8,
        "crop_state": {"center_x": 0.5, "center_y": 0.5, "scale": 1.0},
    }

    full_frame_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info=full_frame_info,
        render=_make_render(pred_box_xyxy=(40.0, 24.0, 60.0, 44.0)),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(full_frame_context) == "zoom_in"

    policy.reset()
    zoomed_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info={
            **full_frame_info,
            "crop_state": {"center_x": 0.5, "center_y": 0.5, "scale": 0.8},
        },
        render=_make_render(pred_box_xyxy=(40.0, 24.0, 60.0, 44.0)),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(zoomed_context) == "right"

    policy.reset()
    zoom_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info=full_frame_info,
        render=_make_render(pred_box_xyxy=(24.0, 24.0, 40.0, 40.0)),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(zoom_context) == "zoom_in"

    policy.reset()
    stop_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info=full_frame_info,
        render=_make_render(pred_box_xyxy=(12.0, 12.0, 52.0, 52.0)),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(stop_context) == "stop"


def test_greedy_top_box_policy_uses_deterministic_low_confidence_fallback() -> None:
    policy = greedy_top_box_policy(
        center_tolerance=0.10,
        target_box_area=0.20,
        min_confident_score=0.25,
    )
    low_confidence_info = {
        "best_iou": 0.0,
        "top_score": 0.1,
        "crop_state": {"center_x": 0.5, "center_y": 0.5, "scale": 1.0},
    }

    full_frame_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info=low_confidence_info,
        render=_make_render(pred_box_xyxy=(40.0, 24.0, 60.0, 44.0), pred_score=0.1),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(full_frame_context) == "zoom_in"

    policy.reset()
    zoomed_context = PolicyContext(
        observation=np.zeros((11,), dtype=np.float32),
        info={
            **low_confidence_info,
            "crop_state": {"center_x": 0.5, "center_y": 0.5, "scale": 0.8},
        },
        render=_make_render(pred_box_xyxy=(40.0, 24.0, 60.0, 44.0), pred_score=0.1),
        action_names=nbv_env.ImageSpaceNBVEnv.ACTION_NAMES,
        episode_index=0,
        step_index=0,
    )
    assert policy.act(zoomed_context) == "stop"


def test_evaluate_policy_collects_metrics_and_saves_outputs(
    env_kwargs: dict[str, object],
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "baseline_eval"

    result = evaluate_policy(
        env_kwargs,
        full_frame_stop(),
        num_episodes=2,
        fixed_indices=[0, 1],
        seed=11,
        output_dir=output_dir,
        policy_name="full_frame_stop",
        env_class=nbv_env.ImageSpaceNBVEnv,
    )

    assert len(result.episode_results) == 2
    assert result.summary["policy_name"] == "full_frame_stop"
    assert result.summary["num_episodes"] == 2
    assert result.summary["mean_steps"] == 1.0
    assert result.summary["mean_episode_return"] == pytest.approx(0.0)
    assert result.summary["mean_top_score_final"] > 0.0
    assert result.summary["mean_runtime_seconds"] > 0.0
    assert result.summary["mean_detector_calls"] == pytest.approx(1.0)
    assert result.summary["mean_normalized_cumulative_processed_area"] == pytest.approx(1.0)
    assert result.summary["success_iou_threshold"] == 0.5
    assert result.episode_results_path == output_dir.resolve() / "episode_results.csv"
    assert result.summary_path == output_dir.resolve() / "summary.json"

    for episode_result in result.episode_results:
        assert episode_result["image_id"].startswith("sample_")
        assert episode_result["episode_return"] == pytest.approx(0.0)
        assert episode_result["steps_taken"] == 1
        assert episode_result["runtime_seconds"] > 0.0
        assert episode_result["detector_calls"] == 1
        assert episode_result["terminated"] is True
        assert episode_result["truncated"] is False
        assert episode_result["cumulative_processed_area"] == pytest.approx(1.0)
        assert episode_result["normalized_cumulative_processed_area"] == pytest.approx(1.0)

    with result.episode_results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["image_id"].startswith("sample_")

    with result.summary_path.open("r", encoding="utf-8") as handle:
        saved_summary = json.load(handle)
    assert saved_summary["policy_name"] == "full_frame_stop"
    assert saved_summary["num_episodes"] == 2
    assert saved_summary["mean_episode_return"] == pytest.approx(0.0)
    assert saved_summary["mean_top_score_final"] > 0.0
    assert saved_summary["mean_runtime_seconds"] > 0.0
    assert saved_summary["mean_detector_calls"] == pytest.approx(1.0)
    assert saved_summary["mean_normalized_cumulative_processed_area"] == pytest.approx(1.0)
    assert Path(saved_summary["episode_results_path"]).exists()
    assert Path(saved_summary["summary_path"]).exists()


def _make_render(
    *,
    pred_box_xyxy: tuple[float, float, float, float],
    pred_score: float = 0.9,
    width: int = 64,
    height: int = 64,
) -> dict[str, object]:
    return {
        "pred_boxes_xyxy_crop": np.asarray([pred_box_xyxy], dtype=np.float32),
        "pred_scores": np.asarray([pred_score], dtype=np.float32),
        "crop_metadata": {
            "resize_width": width,
            "resize_height": height,
        },
    }
