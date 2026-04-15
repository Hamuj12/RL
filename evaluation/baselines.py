"""Baseline policies for the discrete image-space NBV environment."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias

import numpy as np

from env.nbv_env import NBV_ACTION_NAMES, STOP_ACTION_NAME


ActionType: TypeAlias = str | int


@dataclass(slots=True)
class PolicyContext:
    """Bundle the current rollout state passed into a policy."""

    observation: np.ndarray
    info: Mapping[str, Any]
    render: Mapping[str, Any] | None
    action_names: tuple[str, ...]
    episode_index: int
    step_index: int


class SupportsAct(Protocol):
    """Protocol for stateful policy objects."""

    def act(self, context: PolicyContext) -> ActionType:
        """Choose an action for the current step."""


class SupportsReset(Protocol):
    """Optional protocol for policies with episode-local state."""

    def reset(self) -> None:
        """Clear per-episode policy state."""


PolicyLike: TypeAlias = SupportsAct | Callable[[PolicyContext], ActionType]


@dataclass(slots=True)
class FullFrameStopPolicy:
    """Single-shot baseline that immediately stops after the reset crop."""

    name: str = "full_frame_stop"

    def act(self, context: PolicyContext) -> ActionType:
        del context
        return STOP_ACTION_NAME


@dataclass(slots=True)
class RandomPolicy:
    """Uniform random policy over the discrete action set."""

    seed: int | None = None
    action_names: tuple[str, ...] = NBV_ACTION_NAMES
    name: str = "random_policy"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Preserve RNG state across episodes while clearing no local state."""

    def act(self, context: PolicyContext) -> ActionType:
        action_names = context.action_names or self.action_names
        if not action_names:
            raise ValueError("RandomPolicy requires a non-empty action_names sequence.")

        action_index = int(self._rng.integers(len(action_names)))
        return action_names[action_index]


@dataclass(slots=True)
class GreedyTopBoxPolicy:
    """Heuristic policy that follows the current top predicted box."""

    center_tolerance: float = 0.15
    target_box_area: float = 0.20
    improvement_epsilon: float = 1e-4
    stagnation_patience: int = 2
    full_frame_scale_threshold: float = 0.999
    min_confident_score: float = 0.25
    name: str = "greedy_top_box_policy"
    _previous_best_iou: float | None = field(init=False, default=None, repr=False)
    _previous_top_score: float | None = field(init=False, default=None, repr=False)
    _stagnation_steps: int = field(init=False, default=0, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous_best_iou = None
        self._previous_top_score = None
        self._stagnation_steps = 0

    def act(self, context: PolicyContext) -> ActionType:
        top_box_state = _extract_top_box_state(context.render)
        current_best_iou = float(context.info.get("best_iou", 0.0))
        current_top_score = float(context.info.get("top_score", 0.0))
        current_scale = float(dict(context.info.get("crop_state", {})).get("scale", 1.0))
        at_full_frame = current_scale >= self.full_frame_scale_threshold

        improved = (
            self._previous_best_iou is None
            or current_best_iou > self._previous_best_iou + self.improvement_epsilon
            or current_top_score > (self._previous_top_score or 0.0) + self.improvement_epsilon
        )
        if improved:
            self._stagnation_steps = 0
        else:
            self._stagnation_steps += 1

        self._previous_best_iou = current_best_iou
        self._previous_top_score = current_top_score

        if top_box_state is None or current_top_score < self.min_confident_score:
            if at_full_frame and current_scale > 0.101:
                return "zoom_in"
            return STOP_ACTION_NAME

        offset_x = top_box_state.center_x_norm - 0.5
        offset_y = top_box_state.center_y_norm - 0.5
        centered = (
            abs(offset_x) <= self.center_tolerance
            and abs(offset_y) <= self.center_tolerance
        )
        sufficiently_large = top_box_state.area_norm >= self.target_box_area
        if sufficiently_large and centered:
            return STOP_ACTION_NAME
        if self._stagnation_steps >= self.stagnation_patience:
            return STOP_ACTION_NAME

        if not centered:
            if at_full_frame:
                if current_scale <= 0.101:
                    return STOP_ACTION_NAME
                return "zoom_in"
            if abs(offset_x) >= abs(offset_y):
                return "right" if offset_x > 0.0 else "left"
            return "down" if offset_y > 0.0 else "up"

        if current_scale <= 0.101:
            return STOP_ACTION_NAME
        return "zoom_in"


@dataclass(frozen=True, slots=True)
class _TopBoxState:
    center_x_norm: float
    center_y_norm: float
    area_norm: float


def full_frame_stop() -> FullFrameStopPolicy:
    """Construct the immediate-stop full-frame baseline."""

    return FullFrameStopPolicy()


def random_policy(
    *,
    seed: int | None = None,
    action_names: Sequence[str] = NBV_ACTION_NAMES,
) -> RandomPolicy:
    """Construct the uniform-random discrete baseline."""

    return RandomPolicy(seed=seed, action_names=tuple(action_names))


def greedy_top_box_policy(
    *,
    center_tolerance: float = 0.15,
    target_box_area: float = 0.20,
    improvement_epsilon: float = 1e-4,
    stagnation_patience: int = 2,
    full_frame_scale_threshold: float = 0.999,
    min_confident_score: float = 0.25,
) -> GreedyTopBoxPolicy:
    """Construct the top-box-following greedy heuristic baseline."""

    return GreedyTopBoxPolicy(
        center_tolerance=center_tolerance,
        target_box_area=target_box_area,
        improvement_epsilon=improvement_epsilon,
        stagnation_patience=stagnation_patience,
        full_frame_scale_threshold=full_frame_scale_threshold,
        min_confident_score=min_confident_score,
    )


def build_baseline_policies(seed: int = 0) -> dict[str, PolicyLike]:
    """Create the standard set of requested NBV baselines."""

    return {
        "full_frame_stop": full_frame_stop(),
        "random_policy": random_policy(seed=seed),
        "greedy_top_box_policy": greedy_top_box_policy(),
    }


def reset_policy(policy: PolicyLike) -> None:
    """Reset a policy if it exposes episode-local state."""

    if hasattr(policy, "reset"):
        policy_with_reset = policy
        if callable(getattr(policy_with_reset, "reset")):
            getattr(policy_with_reset, "reset")()


def select_action(policy: PolicyLike, context: PolicyContext) -> ActionType:
    """Dispatch to either a callable policy or an object with ``act``."""

    if hasattr(policy, "act"):
        return getattr(policy, "act")(context)
    return policy(context)


def infer_policy_name(policy: PolicyLike) -> str:
    """Infer a stable display name for a policy object."""

    policy_name = getattr(policy, "name", None)
    if isinstance(policy_name, str) and policy_name.strip():
        return policy_name

    callable_name = getattr(policy, "__name__", None)
    if isinstance(callable_name, str) and callable_name.strip():
        return callable_name

    return policy.__class__.__name__


def _extract_top_box_state(render: Mapping[str, Any] | None) -> _TopBoxState | None:
    if render is None:
        return None

    pred_boxes = np.asarray(render.get("pred_boxes_xyxy_crop", ()), dtype=np.float32)
    pred_scores = np.asarray(render.get("pred_scores", ()), dtype=np.float32).reshape(-1)
    if pred_boxes.size == 0 or pred_scores.size == 0:
        return None

    pred_boxes = pred_boxes.reshape(-1, 4)
    if pred_boxes.shape[0] != pred_scores.shape[0]:
        raise ValueError("render() returned mismatched pred_boxes_xyxy_crop and pred_scores.")

    top_index = int(np.argmax(pred_scores))
    top_box = pred_boxes[top_index]

    crop_metadata = dict(render.get("crop_metadata", {}))
    resize_width = float(crop_metadata.get("resize_width", 0.0))
    resize_height = float(crop_metadata.get("resize_height", 0.0))
    if resize_width <= 0.0 or resize_height <= 0.0:
        crop_image = np.asarray(render.get("crop_image", ()))
        if crop_image.ndim < 2:
            return None
        resize_height = float(crop_image.shape[0])
        resize_width = float(crop_image.shape[1])

    crop_pixels = resize_width * resize_height
    if crop_pixels <= 0.0:
        return None

    center_x_norm = float((top_box[0] + top_box[2]) / 2.0 / resize_width)
    center_y_norm = float((top_box[1] + top_box[3]) / 2.0 / resize_height)
    area_norm = float(
        max(0.0, (top_box[2] - top_box[0])) * max(0.0, (top_box[3] - top_box[1])) / crop_pixels
    )
    return _TopBoxState(
        center_x_norm=center_x_norm,
        center_y_norm=center_y_norm,
        area_norm=area_norm,
    )


__all__ = [
    "ActionType",
    "FullFrameStopPolicy",
    "GreedyTopBoxPolicy",
    "PolicyContext",
    "PolicyLike",
    "RandomPolicy",
    "build_baseline_policies",
    "full_frame_stop",
    "greedy_top_box_policy",
    "infer_policy_name",
    "random_policy",
    "reset_policy",
    "select_action",
]
