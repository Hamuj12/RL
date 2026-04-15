"""Gym-like image-space next-best-view environment for budgeted detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from env.box_utils import best_iou_match, box_area_xyxy
from env.crop_utils import (
    CROP_ACTIONS,
    CropRenderMetadata,
    CropState,
    apply_discrete_action,
    init_crop_state,
    map_boxes_to_crop,
    render_crop,
)
from env.dataset import YoloDetectionDataset
from env.detector import FrozenDetector


STOP_ACTION_NAME = "stop"
NBV_ACTION_NAMES = (*CROP_ACTIONS, STOP_ACTION_NAME)
NBV_ACTION_TO_INDEX = {
    action_name: action_index for action_index, action_name in enumerate(NBV_ACTION_NAMES)
}
REWARD_MODE_CURRENT_POSITIVE_DELTA = "current_positive_delta"
REWARD_MODE_SIGNED_DELTA = "signed_delta"
REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS = "signed_delta_plus_stop_bonus"
NBV_REWARD_MODES = (
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
    REWARD_MODE_SIGNED_DELTA,
    REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
)
DEFAULT_STOP_IOU_THRESHOLD = 0.8
DEFAULT_STOP_BONUS = 0.05


@dataclass(slots=True)
class _CropEvaluation:
    """Cache all detector-facing outputs for the current crop."""

    crop_image: Image.Image
    crop_metadata: CropRenderMetadata
    crop_gt_boxes_xyxy: np.ndarray
    pred_boxes_xyxy: np.ndarray
    pred_scores: np.ndarray
    pred_classes: np.ndarray
    best_iou: float
    top_score: float
    top_box_center_x_norm: float
    top_box_center_y_norm: float
    top_box_area_norm: float
    crop_area: float

    @property
    def num_gt_boxes_crop(self) -> int:
        return int(self.crop_gt_boxes_xyxy.shape[0])

    @property
    def num_pred_boxes(self) -> int:
        return int(self.pred_boxes_xyxy.shape[0])


class ImageSpaceNBVEnv:
    """Discrete-action image-space RL environment for next-best-view detection.

    The environment keeps a lightweight Gym-style API without requiring Gym as
    a runtime dependency. Observation vectors are compact detector summaries
    intended for PPO-style policies in a later phase.
    """

    metadata = {"render_modes": ["dict"]}
    ACTION_NAMES = NBV_ACTION_NAMES
    ACTION_TO_INDEX = NBV_ACTION_TO_INDEX
    STOP_ACTION_INDEX = NBV_ACTION_TO_INDEX[STOP_ACTION_NAME]
    OBSERVATION_SIZE = 11

    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        model_path: str | Path,
        max_steps: int = 5,
        output_size: tuple[int, int] = (256, 256),
        lambda_cost: float = 0.1,
        conf_threshold: float = 0.25,
        device: str | None = None,
        load_images: bool = True,
        seed: int | None = None,
        reward_mode: str = REWARD_MODE_CURRENT_POSITIVE_DELTA,
        stop_iou_threshold: float = DEFAULT_STOP_IOU_THRESHOLD,
        stop_bonus: float = DEFAULT_STOP_BONUS,
    ) -> None:
        if int(max_steps) < 1:
            raise ValueError(f"max_steps must be positive, got {max_steps!r}.")

        output_width = int(output_size[0])
        output_height = int(output_size[1])
        if output_width < 1 or output_height < 1:
            raise ValueError(f"output_size must contain positive integers, got {output_size!r}.")

        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split = YoloDetectionDataset.normalize_split(split)
        self.model_path = str(model_path)
        self.max_steps = int(max_steps)
        self.output_size = (output_width, output_height)
        self.lambda_cost = float(lambda_cost)
        self.conf_threshold = float(conf_threshold)
        self.device = device
        self.load_images = bool(load_images)
        self.initial_seed = seed
        self.reward_mode = self._normalize_reward_mode(reward_mode)
        self.stop_iou_threshold = float(stop_iou_threshold)
        self.stop_bonus = float(stop_bonus)

        if not 0.0 <= self.stop_iou_threshold <= 1.0:
            raise ValueError(
                "stop_iou_threshold must be between 0 and 1, "
                f"got {stop_iou_threshold!r}."
            )
        if self.stop_bonus < 0.0:
            raise ValueError(f"stop_bonus must be non-negative, got {stop_bonus!r}.")

        self.dataset = YoloDetectionDataset(
            dataset_root=self.dataset_root,
            split=self.split,
            load_images=self.load_images,
        )
        if len(self.dataset) == 0:
            raise RuntimeError("ImageSpaceNBVEnv requires a non-empty dataset split.")

        self.detector = FrozenDetector(
            model_path=model_path,
            device=device,
            conf_threshold=conf_threshold,
        )
        self.rng = np.random.default_rng(seed)

        # One full-frame equivalent is the unit budget. The cumulative fields are
        # stored directly in those units, so their normalized form is identical.
        self._max_episode_processed_area = float(self.max_steps + 1)

        self._current_sample_index: int | None = None
        self._current_sample: dict[str, Any] | None = None
        self._full_image: Image.Image | None = None
        self._crop_state: CropState | None = None
        self._current_evaluation: _CropEvaluation | None = None
        self._current_step = 0
        self._previous_action_index = -1
        self._last_action_name = "reset"
        self._last_reward = 0.0
        self._terminated = False
        self._truncated = False
        self._cumulative_processed_area = 0.0
        self._detector_calls = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode and return the initial observation and info."""

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        selected_index = self._resolve_reset_index(options)
        sample = dict(self.dataset[selected_index])
        full_image = self._load_sample_image(sample)

        self._current_sample_index = selected_index
        self._current_sample = sample
        self._full_image = full_image
        self._crop_state = init_crop_state()
        self._current_step = 0
        self._previous_action_index = -1
        self._last_action_name = "reset"
        self._last_reward = 0.0
        self._terminated = False
        self._truncated = False
        self._detector_calls = 0

        evaluation = self._evaluate_crop(self._crop_state)
        self._current_evaluation = evaluation
        self._cumulative_processed_area = float(evaluation.crop_area)

        observation = self._build_observation()
        info = self._build_info(reward=0.0, terminated=False, truncated=False)
        return observation, info

    def step(self, action: str | int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one discrete action and return the next observation tuple."""

        self._require_active_episode()

        action_index, action_name = self._normalize_action(action)
        current_state = self._require_crop_state()
        current_evaluation = self._require_evaluation()
        previous_best_iou = current_evaluation.best_iou

        if action_name == STOP_ACTION_NAME:
            evaluation = current_evaluation
            reward = self._compute_stop_reward(best_iou=float(evaluation.best_iou))
            terminated = True
            truncated = False
        else:
            next_state = apply_discrete_action(current_state, action_name)
            evaluation = self._evaluate_crop(next_state)

            self._crop_state = next_state
            self._current_evaluation = evaluation
            self._previous_action_index = action_index
            self._cumulative_processed_area += float(evaluation.crop_area)

            reward = self._compute_transition_reward(
                previous_best_iou=float(previous_best_iou),
                current_best_iou=float(evaluation.best_iou),
                crop_area=float(evaluation.crop_area),
            )
            terminated = False

        self._current_step += 1
        self._last_action_name = action_name
        if action_name != STOP_ACTION_NAME:
            truncated = self._current_step >= self.max_steps

        self._last_reward = reward
        self._terminated = terminated
        self._truncated = truncated

        observation = self._build_observation()
        info = self._build_info(reward=reward, terminated=terminated, truncated=truncated)
        return observation, reward, terminated, truncated, info

    def render(self, mode: str = "dict") -> dict[str, Any]:
        """Return a lightweight render dictionary for later plotting/debugging."""

        if mode != "dict":
            raise ValueError(f"Unsupported render mode {mode!r}. Expected 'dict'.")

        sample = self._require_sample()
        evaluation = self._require_evaluation()
        crop_image_array = np.asarray(evaluation.crop_image, dtype=np.uint8).copy()

        return {
            "image_id": str(sample["image_id"]),
            "step_index": int(self._current_step),
            "action_name": self._last_action_name,
            "crop_state": self._crop_state_dict(),
            "crop_xyxy_full": tuple(
                int(value) for value in evaluation.crop_metadata["crop_xyxy_full"]
            ),
            "crop_metadata": dict(evaluation.crop_metadata),
            "crop_image": crop_image_array,
            "gt_boxes_xyxy_crop": evaluation.crop_gt_boxes_xyxy.copy(),
            "pred_boxes_xyxy_crop": evaluation.pred_boxes_xyxy.copy(),
            "pred_scores": evaluation.pred_scores.copy(),
            "pred_classes": evaluation.pred_classes.copy(),
            "best_iou": float(evaluation.best_iou),
            "top_score": float(evaluation.top_score),
            "crop_area": float(evaluation.crop_area),
            "cumulative_processed_area": float(self._cumulative_processed_area),
            "normalized_cumulative_processed_area": float(
                self._normalized_cumulative_processed_area()
            ),
            "detector_calls": int(self._detector_calls),
            "normalized_remaining_budget": float(self._normalized_remaining_budget()),
            "reward": float(self._last_reward),
            "reward_mode": self.reward_mode,
            "terminated": bool(self._terminated),
            "truncated": bool(self._truncated),
        }

    def close(self) -> None:
        """Release cached episode state."""

        self._current_sample_index = None
        self._current_sample = None
        self._full_image = None
        self._crop_state = None
        self._current_evaluation = None
        self._current_step = 0
        self._previous_action_index = -1
        self._last_action_name = "reset"
        self._last_reward = 0.0
        self._terminated = False
        self._truncated = False
        self._cumulative_processed_area = 0.0
        self._detector_calls = 0

    def _resolve_reset_index(self, options: Mapping[str, Any] | None) -> int:
        options_dict = dict(options or {})
        if "index" in options_dict and options_dict["index"] is not None:
            selected_index = int(options_dict["index"])
        else:
            selected_index = int(self.rng.integers(len(self.dataset)))

        if selected_index < 0 or selected_index >= len(self.dataset):
            raise IndexError(
                f"Reset index {selected_index} is out of range for split length {len(self.dataset)}."
            )
        return selected_index

    def _load_sample_image(self, sample: Mapping[str, Any]) -> Image.Image:
        image = sample.get("image")
        if isinstance(image, Image.Image):
            return image if image.mode == "RGB" else image.convert("RGB")

        image_path = Path(str(sample["image_path"])).expanduser().resolve()
        with Image.open(image_path) as handle:
            return handle.convert("RGB")

    def _evaluate_crop(self, crop_state: CropState) -> _CropEvaluation:
        full_image = self._require_full_image()
        sample = self._require_sample()

        crop_image, crop_metadata = render_crop(
            full_image,
            crop_state,
            output_size=self.output_size,
        )
        crop_gt_boxes = map_boxes_to_crop(sample["boxes_xyxy"], crop_metadata)
        predictions = self.detector.predict_image(crop_image)
        self._detector_calls += 1
        pred_boxes = predictions["boxes_xyxy"]
        pred_scores = predictions["scores"]
        pred_classes = predictions["classes"]

        best_iou, _, _ = best_iou_match(pred_boxes, crop_gt_boxes)
        top_score, center_x_norm, center_y_norm, area_norm = self._top_detection_summary(
            pred_boxes_xyxy=pred_boxes,
            pred_scores=pred_scores,
            crop_metadata=crop_metadata,
        )

        full_image_area = float(full_image.width * full_image.height)
        crop_area = (
            float(crop_metadata["crop_width_full"] * crop_metadata["crop_height_full"])
            / full_image_area
        )

        return _CropEvaluation(
            crop_image=crop_image,
            crop_metadata=crop_metadata,
            crop_gt_boxes_xyxy=crop_gt_boxes,
            pred_boxes_xyxy=pred_boxes.astype(np.float32, copy=False),
            pred_scores=pred_scores.astype(np.float32, copy=False),
            pred_classes=pred_classes.astype(np.int64, copy=False),
            best_iou=float(best_iou),
            top_score=float(top_score),
            top_box_center_x_norm=float(center_x_norm),
            top_box_center_y_norm=float(center_y_norm),
            top_box_area_norm=float(area_norm),
            crop_area=float(crop_area),
        )

    def _build_observation(self) -> np.ndarray:
        crop_state = self._require_crop_state()
        evaluation = self._require_evaluation()

        observation = np.array(
            [
                crop_state.center_x,
                crop_state.center_y,
                crop_state.scale,
                self._normalized_remaining_budget(),
                float(self._previous_action_index),
                float(evaluation.num_pred_boxes),
                evaluation.top_score,
                evaluation.best_iou,
                evaluation.top_box_center_x_norm,
                evaluation.top_box_center_y_norm,
                evaluation.top_box_area_norm,
            ],
            dtype=np.float32,
        )
        return observation

    def _build_info(self, *, reward: float, terminated: bool, truncated: bool) -> dict[str, Any]:
        sample = self._require_sample()
        evaluation = self._require_evaluation()

        return {
            "image_id": str(sample["image_id"]),
            "step_index": int(self._current_step),
            "action_name": self._last_action_name,
            "crop_state": self._crop_state_dict(),
            "crop_xyxy_full": tuple(
                int(value) for value in evaluation.crop_metadata["crop_xyxy_full"]
            ),
            "num_gt_boxes_crop": int(evaluation.num_gt_boxes_crop),
            "num_pred_boxes": int(evaluation.num_pred_boxes),
            "best_iou": float(evaluation.best_iou),
            "top_score": float(evaluation.top_score),
            "crop_area": float(evaluation.crop_area),
            "cumulative_processed_area": float(self._cumulative_processed_area),
            "normalized_cumulative_processed_area": float(
                self._normalized_cumulative_processed_area()
            ),
            "detector_calls": int(self._detector_calls),
            "reward": float(reward),
            "reward_mode": self.reward_mode,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }

    def _compute_transition_reward(
        self,
        *,
        previous_best_iou: float,
        current_best_iou: float,
        crop_area: float,
    ) -> float:
        delta_iou = float(current_best_iou) - float(previous_best_iou)
        if self.reward_mode == REWARD_MODE_CURRENT_POSITIVE_DELTA:
            reward = max(0.0, delta_iou)
        else:
            reward = delta_iou
        reward -= self.lambda_cost * float(crop_area)
        return float(reward)

    def _compute_stop_reward(self, *, best_iou: float) -> float:
        if (
            self.reward_mode == REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS
            and float(best_iou) >= self.stop_iou_threshold
        ):
            return float(self.stop_bonus)
        return 0.0

    def _crop_state_dict(self) -> dict[str, float]:
        crop_state = self._require_crop_state()
        return {
            "center_x": float(crop_state.center_x),
            "center_y": float(crop_state.center_y),
            "scale": float(crop_state.scale),
        }

    def _normalized_cumulative_processed_area(self) -> float:
        return float(self._cumulative_processed_area)

    def _normalized_remaining_budget(self) -> float:
        used_fraction = self._normalized_cumulative_processed_area() / self._max_episode_processed_area
        return float(np.clip(1.0 - used_fraction, 0.0, 1.0))

    @staticmethod
    def _top_detection_summary(
        *,
        pred_boxes_xyxy: np.ndarray,
        pred_scores: np.ndarray,
        crop_metadata: CropRenderMetadata,
    ) -> tuple[float, float, float, float]:
        if pred_boxes_xyxy.shape[0] == 0 or pred_scores.shape[0] == 0:
            return 0.0, 0.0, 0.0, 0.0

        top_index = int(np.argmax(pred_scores))
        top_box = pred_boxes_xyxy[top_index]
        resize_width = float(crop_metadata["resize_width"])
        resize_height = float(crop_metadata["resize_height"])
        crop_pixels = resize_width * resize_height

        center_x = float((top_box[0] + top_box[2]) / 2.0 / resize_width)
        center_y = float((top_box[1] + top_box[3]) / 2.0 / resize_height)
        area = float(box_area_xyxy(top_box.reshape(1, 4))[0] / crop_pixels)
        return float(pred_scores[top_index]), center_x, center_y, area

    def _normalize_action(self, action: str | int) -> tuple[int, str]:
        if isinstance(action, str):
            action_name = action.strip().lower()
            if action_name not in self.ACTION_TO_INDEX:
                raise ValueError(
                    f"Unsupported action {action!r}. Expected one of {self.ACTION_NAMES}."
                )
            return self.ACTION_TO_INDEX[action_name], action_name

        action_index = int(action)
        if action_index < 0 or action_index >= len(self.ACTION_NAMES):
            raise ValueError(
                f"Unsupported action index {action_index}. Valid range is "
                f"[0, {len(self.ACTION_NAMES) - 1}]."
            )
        return action_index, self.ACTION_NAMES[action_index]

    @staticmethod
    def _normalize_reward_mode(reward_mode: str) -> str:
        normalized_mode = str(reward_mode).strip().lower()
        if normalized_mode not in NBV_REWARD_MODES:
            raise ValueError(
                f"Unsupported reward_mode {reward_mode!r}. Expected one of {NBV_REWARD_MODES}."
            )
        return normalized_mode

    def _require_active_episode(self) -> None:
        if self._current_sample is None or self._crop_state is None or self._current_evaluation is None:
            raise RuntimeError("Call reset() before step() or render().")
        if self._terminated or self._truncated:
            raise RuntimeError("Episode is done. Call reset() before stepping again.")

    def _require_sample(self) -> dict[str, Any]:
        if self._current_sample is None:
            raise RuntimeError("Call reset() before using the environment.")
        return self._current_sample

    def _require_full_image(self) -> Image.Image:
        if self._full_image is None:
            raise RuntimeError("Call reset() before using the environment.")
        return self._full_image

    def _require_crop_state(self) -> CropState:
        if self._crop_state is None:
            raise RuntimeError("Call reset() before using the environment.")
        return self._crop_state

    def _require_evaluation(self) -> _CropEvaluation:
        if self._current_evaluation is None:
            raise RuntimeError("Call reset() before using the environment.")
        return self._current_evaluation


__all__ = [
    "DEFAULT_STOP_BONUS",
    "DEFAULT_STOP_IOU_THRESHOLD",
    "ImageSpaceNBVEnv",
    "NBV_ACTION_NAMES",
    "NBV_ACTION_TO_INDEX",
    "NBV_REWARD_MODES",
    "REWARD_MODE_CURRENT_POSITIVE_DELTA",
    "REWARD_MODE_SIGNED_DELTA",
    "REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS",
    "STOP_ACTION_NAME",
]
