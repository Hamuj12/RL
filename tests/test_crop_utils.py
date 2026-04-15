"""Unit tests for crop-state rendering utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image

from env.crop_utils import (
    CropState,
    apply_discrete_action,
    clip_crop_state,
    crop_state_to_xyxy,
    init_crop_state,
    map_boxes_to_crop,
    render_crop,
)


def test_init_crop_state_returns_centered_full_image() -> None:
    state = init_crop_state()

    assert state == CropState(center_x=0.5, center_y=0.5, scale=1.0)


def test_apply_discrete_action_moves_crop_in_expected_directions() -> None:
    start_state = CropState(center_x=0.5, center_y=0.5, scale=0.5)

    moved_up = apply_discrete_action(start_state, "up")
    moved_down = apply_discrete_action(start_state, "down")
    moved_left = apply_discrete_action(start_state, "left")
    moved_right = apply_discrete_action(start_state, "right")
    stayed = apply_discrete_action(start_state, "stay")

    assert moved_up.center_y < start_state.center_y
    assert moved_down.center_y > start_state.center_y
    assert moved_left.center_x < start_state.center_x
    assert moved_right.center_x > start_state.center_x
    assert stayed == start_state

    np.testing.assert_allclose(moved_up.center_y, 0.45)
    np.testing.assert_allclose(moved_right.center_x, 0.55)


def test_apply_discrete_action_zoom_changes_scale_and_respects_maximum() -> None:
    start_state = CropState(center_x=0.5, center_y=0.5, scale=0.5)

    zoomed_in = apply_discrete_action(start_state, "zoom_in")
    zoomed_out = apply_discrete_action(start_state, "zoom_out")
    zoomed_out_from_full = apply_discrete_action(init_crop_state(), "zoom_out")

    assert zoomed_in.scale < start_state.scale
    assert zoomed_out.scale > start_state.scale
    np.testing.assert_allclose(zoomed_in.scale, 0.4)
    np.testing.assert_allclose(zoomed_out.scale, 0.625)
    np.testing.assert_allclose(zoomed_out_from_full.scale, 1.0)


def test_clip_crop_state_keeps_crop_fully_inside_normalized_bounds() -> None:
    clipped = clip_crop_state(CropState(center_x=0.05, center_y=0.98, scale=0.4))

    np.testing.assert_allclose(clipped.center_x, 0.2)
    np.testing.assert_allclose(clipped.center_y, 0.8)
    np.testing.assert_allclose(clipped.scale, 0.4)


def test_crop_state_to_xyxy_returns_valid_bounds_inside_image() -> None:
    xyxy = crop_state_to_xyxy(CropState(center_x=0.5, center_y=0.5, scale=0.5), 100, 80)

    assert xyxy == (25, 20, 75, 60)
    assert 0 <= xyxy[0] < xyxy[2] <= 100
    assert 0 <= xyxy[1] < xyxy[3] <= 80


def test_render_crop_returns_requested_output_size_and_metadata() -> None:
    image = Image.new("RGB", (100, 80), color=(12, 34, 56))

    rendered, metadata = render_crop(
        image,
        CropState(center_x=0.5, center_y=0.5, scale=0.5),
        output_size=(256, 256),
    )

    assert rendered.size == (256, 256)
    assert metadata["crop_xyxy_full"] == (25, 20, 75, 60)
    assert metadata["crop_width_full"] == 50
    assert metadata["crop_height_full"] == 40
    assert metadata["resize_width"] == 256
    assert metadata["resize_height"] == 256
    np.testing.assert_allclose(metadata["scale_x_to_crop"], 256.0 / 50.0)
    np.testing.assert_allclose(metadata["scale_y_to_crop"], 256.0 / 40.0)


def test_map_boxes_to_crop_keeps_clips_and_drops_boxes() -> None:
    image = Image.new("RGB", (100, 100), color=(0, 0, 0))
    _, metadata = render_crop(
        image,
        CropState(center_x=0.5, center_y=0.5, scale=0.5),
        output_size=(100, 100),
    )
    boxes_xyxy = np.array(
        [
            [30.0, 30.0, 50.0, 50.0],
            [0.0, 20.0, 40.0, 60.0],
            [80.0, 80.0, 90.0, 90.0],
        ],
        dtype=np.float32,
    )

    mapped = map_boxes_to_crop(boxes_xyxy, metadata)

    expected = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [0.0, 0.0, 30.0, 70.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(mapped, expected)


def test_map_boxes_to_crop_handles_empty_inputs() -> None:
    image = Image.new("RGB", (64, 64), color=(0, 0, 0))
    _, metadata = render_crop(image, init_crop_state(), output_size=(64, 64))

    mapped = map_boxes_to_crop(np.zeros((0, 4), dtype=np.float32), metadata)

    assert mapped.shape == (0, 4)
    assert mapped.dtype == np.float32
