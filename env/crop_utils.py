"""Crop-state utilities for image-space next-best-view rendering.

Coordinate conventions:

- ``CropState`` stores a normalized crop center in full-image coordinates.
- ``scale`` is the retained fraction of the full image width and height.
- ``crop_state_to_xyxy`` returns absolute pixel-edge bounds in ``[x1, y1, x2, y2]``
  format with ``x2`` and ``y2`` treated as exclusive bounds. This matches the
  PIL ``Image.crop`` convention and the rest of the repo's ``xyxy`` handling.
- ``render_crop`` always crops from the original full-resolution image passed
  to the function. It does not recursively crop from previous renderings.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Final, TypedDict

import numpy as np
from PIL import Image


DEFAULT_MOVE_STEP_FRACTION: Final[float] = 0.1
DEFAULT_ZOOM_IN_FACTOR: Final[float] = 0.8
DEFAULT_ZOOM_OUT_FACTOR: Final[float] = 1.25
DEFAULT_MIN_SCALE: Final[float] = 0.1
DEFAULT_MAX_SCALE: Final[float] = 1.0
DEFAULT_OUTPUT_SIZE: Final[tuple[int, int]] = (256, 256)

CROP_ACTIONS: Final[tuple[str, ...]] = (
    "up",
    "down",
    "left",
    "right",
    "stay",
    "zoom_in",
    "zoom_out",
)
CROP_ACTION_TO_INDEX: Final[dict[str, int]] = {
    action_name: action_index for action_index, action_name in enumerate(CROP_ACTIONS)
}


@dataclass(frozen=True, slots=True)
class CropState:
    """Normalized crop state centered in full-image coordinates.

    Attributes:
        center_x: Horizontal crop center in ``[0, 1]`` over the full image.
        center_y: Vertical crop center in ``[0, 1]`` over the full image.
        scale: Retained fraction of the full-image width and height. A value of
            ``1.0`` means the crop covers the entire original image.
    """

    center_x: float
    center_y: float
    scale: float


class CropRenderMetadata(TypedDict):
    """Metadata describing how a crop was rendered and resized."""

    crop_xyxy_full: tuple[int, int, int, int]
    crop_width_full: int
    crop_height_full: int
    resize_width: int
    resize_height: int
    scale_x_to_crop: float
    scale_y_to_crop: float


def init_crop_state() -> CropState:
    """Return the default initial crop state covering the full image."""
    return CropState(center_x=0.5, center_y=0.5, scale=1.0)


def apply_discrete_action(
    crop_state: CropState,
    action: str | int,
    *,
    move_step_fraction: float = DEFAULT_MOVE_STEP_FRACTION,
    zoom_in_factor: float = DEFAULT_ZOOM_IN_FACTOR,
    zoom_out_factor: float = DEFAULT_ZOOM_OUT_FACTOR,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> CropState:
    """Apply a discrete v1 crop action and return the updated crop state.

    Movement actions translate the crop center by
    ``move_step_fraction * current_scale`` so panning naturally becomes smaller
    as the crop zooms in.
    """

    _validate_scale_bounds(min_scale=min_scale, max_scale=max_scale)
    clipped_state = clip_crop_state(crop_state, min_scale=min_scale, max_scale=max_scale)
    action_name = _normalize_action(action)
    move_delta = float(move_step_fraction) * clipped_state.scale

    next_center_x = clipped_state.center_x
    next_center_y = clipped_state.center_y
    next_scale = clipped_state.scale

    if action_name == "up":
        next_center_y -= move_delta
    elif action_name == "down":
        next_center_y += move_delta
    elif action_name == "left":
        next_center_x -= move_delta
    elif action_name == "right":
        next_center_x += move_delta
    elif action_name == "zoom_in":
        next_scale *= float(zoom_in_factor)
    elif action_name == "zoom_out":
        next_scale *= float(zoom_out_factor)
    elif action_name != "stay":
        raise ValueError(f"Unsupported crop action: {action_name!r}")

    return clip_crop_state(
        CropState(center_x=next_center_x, center_y=next_center_y, scale=next_scale),
        min_scale=min_scale,
        max_scale=max_scale,
    )


def crop_state_to_xyxy(
    crop_state: CropState,
    image_width: int,
    image_height: int,
    *,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> tuple[int, int, int, int]:
    """Convert a normalized crop state into absolute full-image ``xyxy`` bounds."""

    width = _validate_positive_int(image_width, name="image_width")
    height = _validate_positive_int(image_height, name="image_height")
    clipped_state = clip_crop_state(crop_state, min_scale=min_scale, max_scale=max_scale)

    crop_width = min(width, max(1, _round_half_up(clipped_state.scale * width)))
    crop_height = min(height, max(1, _round_half_up(clipped_state.scale * height)))

    center_x_pixels = clipped_state.center_x * width
    center_y_pixels = clipped_state.center_y * height

    x1 = _round_half_up(center_x_pixels - (crop_width / 2.0))
    y1 = _round_half_up(center_y_pixels - (crop_height / 2.0))

    x1 = int(np.clip(x1, 0, width - crop_width))
    y1 = int(np.clip(y1, 0, height - crop_height))
    x2 = x1 + crop_width
    y2 = y1 + crop_height
    return (x1, y1, x2, y2)


def clip_crop_state(
    crop_state: CropState,
    *,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
) -> CropState:
    """Clip a crop state so the crop stays valid and fully inside the image."""

    _validate_scale_bounds(min_scale=min_scale, max_scale=max_scale)

    center_x = _validate_finite_float(crop_state.center_x, name="center_x")
    center_y = _validate_finite_float(crop_state.center_y, name="center_y")
    scale = _validate_finite_float(crop_state.scale, name="scale")

    clamped_scale = float(np.clip(scale, min_scale, min(max_scale, 1.0)))
    half_extent = clamped_scale / 2.0

    clamped_center_x = float(np.clip(center_x, half_extent, 1.0 - half_extent))
    clamped_center_y = float(np.clip(center_y, half_extent, 1.0 - half_extent))
    return CropState(center_x=clamped_center_x, center_y=clamped_center_y, scale=clamped_scale)


def render_crop(
    full_image: Image.Image,
    crop_state: CropState,
    output_size: tuple[int, int] = DEFAULT_OUTPUT_SIZE,
    *,
    min_scale: float = DEFAULT_MIN_SCALE,
    max_scale: float = DEFAULT_MAX_SCALE,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> tuple[Image.Image, CropRenderMetadata]:
    """Render a resized crop from the original full-resolution image."""

    if not isinstance(full_image, Image.Image):
        raise TypeError(f"Expected a PIL image, got {type(full_image)!r}.")

    resize_width = _validate_positive_int(output_size[0], name="output_size[0]")
    resize_height = _validate_positive_int(output_size[1], name="output_size[1]")
    crop_xyxy_full = crop_state_to_xyxy(
        crop_state,
        image_width=full_image.width,
        image_height=full_image.height,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    crop_width_full = crop_xyxy_full[2] - crop_xyxy_full[0]
    crop_height_full = crop_xyxy_full[3] - crop_xyxy_full[1]

    cropped = full_image.crop(crop_xyxy_full)
    resized = cropped.resize((resize_width, resize_height), resample=resample)

    metadata: CropRenderMetadata = {
        "crop_xyxy_full": crop_xyxy_full,
        "crop_width_full": crop_width_full,
        "crop_height_full": crop_height_full,
        "resize_width": resize_width,
        "resize_height": resize_height,
        "scale_x_to_crop": resize_width / float(crop_width_full),
        "scale_y_to_crop": resize_height / float(crop_height_full),
    }
    return resized, metadata


def map_boxes_to_crop(
    boxes_xyxy: np.ndarray | list[list[float]] | list[tuple[float, float, float, float]],
    crop_metadata: CropRenderMetadata,
) -> np.ndarray:
    """Map full-image ``xyxy`` boxes into resized crop-local coordinates.

    Boxes that do not overlap the crop are removed. Intersecting boxes are
    clipped to the crop bounds before being transformed into the resized crop's
    local coordinate system.
    """

    boxes = _as_boxes_array(boxes_xyxy)
    if boxes.shape[0] == 0:
        return boxes.copy()

    crop_x1, crop_y1, crop_x2, crop_y2 = crop_metadata["crop_xyxy_full"]
    clipped = boxes.copy()
    clipped[:, 0] = np.maximum(clipped[:, 0], float(crop_x1))
    clipped[:, 1] = np.maximum(clipped[:, 1], float(crop_y1))
    clipped[:, 2] = np.minimum(clipped[:, 2], float(crop_x2))
    clipped[:, 3] = np.minimum(clipped[:, 3], float(crop_y2))

    keep_mask = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    if not np.any(keep_mask):
        return np.zeros((0, 4), dtype=np.float32)

    kept_boxes = clipped[keep_mask]
    kept_boxes[:, [0, 2]] -= float(crop_x1)
    kept_boxes[:, [1, 3]] -= float(crop_y1)
    kept_boxes[:, [0, 2]] *= float(crop_metadata["scale_x_to_crop"])
    kept_boxes[:, [1, 3]] *= float(crop_metadata["scale_y_to_crop"])

    kept_boxes[:, [0, 2]] = np.clip(
        kept_boxes[:, [0, 2]],
        0.0,
        float(crop_metadata["resize_width"]),
    )
    kept_boxes[:, [1, 3]] = np.clip(
        kept_boxes[:, [1, 3]],
        0.0,
        float(crop_metadata["resize_height"]),
    )
    return kept_boxes.astype(np.float32, copy=False)


def _normalize_action(action: str | int) -> str:
    """Normalize a user-provided discrete action into its string name."""

    if isinstance(action, str):
        action_name = action.strip().lower()
        if action_name not in CROP_ACTION_TO_INDEX:
            raise ValueError(f"Unsupported crop action {action!r}. Expected one of {CROP_ACTIONS}.")
        return action_name

    if isinstance(action, Integral):
        action_index = int(action)
        if action_index < 0 or action_index >= len(CROP_ACTIONS):
            raise ValueError(
                f"Unsupported crop action index {action_index}. Valid range is [0, {len(CROP_ACTIONS) - 1}]."
            )
        return CROP_ACTIONS[action_index]

    raise TypeError(f"Action must be a string or integer index, got {type(action)!r}.")


def _round_half_up(value: float) -> int:
    """Round to the nearest integer using half-up semantics."""
    return int(np.floor(float(value) + 0.5))


def _validate_scale_bounds(*, min_scale: float, max_scale: float) -> None:
    """Validate scale clipping bounds."""

    min_scale_value = _validate_finite_float(min_scale, name="min_scale")
    max_scale_value = _validate_finite_float(max_scale, name="max_scale")
    if min_scale_value <= 0.0:
        raise ValueError(f"min_scale must be positive, got {min_scale_value}.")
    if max_scale_value <= 0.0:
        raise ValueError(f"max_scale must be positive, got {max_scale_value}.")
    if min_scale_value > max_scale_value:
        raise ValueError(
            f"min_scale must be less than or equal to max_scale, got {min_scale_value} > {max_scale_value}."
        )


def _validate_finite_float(value: float, *, name: str) -> float:
    """Validate that a scalar value is finite and return it as ``float``."""

    float_value = float(value)
    if not np.isfinite(float_value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float_value


def _validate_positive_int(value: int, *, name: str) -> int:
    """Validate that an integer-like value is strictly positive."""

    int_value = int(value)
    if int_value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return int_value


def _as_boxes_array(
    boxes_xyxy: np.ndarray | list[list[float]] | list[tuple[float, float, float, float]]
) -> np.ndarray:
    """Convert input boxes to a ``(N, 4)`` float32 NumPy array."""

    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if boxes.ndim == 1:
        if boxes.shape[0] != 4:
            raise ValueError(f"Expected boxes with 4 values, got shape {boxes.shape}.")
        return boxes.reshape(1, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected boxes with shape (N, 4), got shape {boxes.shape}.")
    return boxes.astype(np.float32, copy=False)


__all__ = [
    "CROP_ACTIONS",
    "CROP_ACTION_TO_INDEX",
    "CropRenderMetadata",
    "CropState",
    "DEFAULT_MAX_SCALE",
    "DEFAULT_MIN_SCALE",
    "DEFAULT_MOVE_STEP_FRACTION",
    "DEFAULT_OUTPUT_SIZE",
    "DEFAULT_ZOOM_IN_FACTOR",
    "DEFAULT_ZOOM_OUT_FACTOR",
    "apply_discrete_action",
    "clip_crop_state",
    "crop_state_to_xyxy",
    "init_crop_state",
    "map_boxes_to_crop",
    "render_crop",
]
