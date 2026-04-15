"""Unit tests for bounding-box utilities."""

from __future__ import annotations

import numpy as np

from env.box_utils import (
    best_iou_match,
    box_area_xyxy,
    clip_boxes_xyxy,
    pairwise_iou,
    xywhn_to_xyxy,
    xyxy_to_xywhn,
)


def test_pairwise_iou_exact_overlap_is_one() -> None:
    boxes_a = np.array([[10.0, 20.0, 50.0, 80.0]], dtype=np.float32)
    boxes_b = np.array([[10.0, 20.0, 50.0, 80.0]], dtype=np.float32)

    iou = pairwise_iou(boxes_a, boxes_b)

    np.testing.assert_allclose(iou, np.array([[1.0]], dtype=np.float32))


def test_pairwise_iou_no_overlap_is_zero() -> None:
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    boxes_b = np.array([[20.0, 20.0, 30.0, 30.0]], dtype=np.float32)

    iou = pairwise_iou(boxes_a, boxes_b)

    np.testing.assert_allclose(iou, np.array([[0.0]], dtype=np.float32))


def test_pairwise_iou_partial_overlap_matches_expected_value() -> None:
    boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    boxes_b = np.array([[5.0, 5.0, 15.0, 15.0]], dtype=np.float32)

    iou = pairwise_iou(boxes_a, boxes_b)

    expected_iou = 25.0 / 175.0
    np.testing.assert_allclose(iou, np.array([[expected_iou]], dtype=np.float32))


def test_empty_inputs_are_handled_gracefully() -> None:
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    non_empty_boxes = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

    iou_empty_rows = pairwise_iou(empty_boxes, non_empty_boxes)
    iou_empty_cols = pairwise_iou(non_empty_boxes, empty_boxes)
    best_iou, pred_index, gt_index = best_iou_match(empty_boxes, non_empty_boxes)

    assert iou_empty_rows.shape == (0, 1)
    assert iou_empty_cols.shape == (1, 0)
    assert best_iou == 0.0
    assert pred_index == -1
    assert gt_index == -1


def test_xywhn_xyxy_roundtrip_preserves_valid_boxes() -> None:
    width = 640
    height = 480
    boxes_xywhn = np.array(
        [
            [0.50, 0.50, 0.25, 0.50],
            [0.25, 0.75, 0.10, 0.20],
        ],
        dtype=np.float32,
    )

    boxes_xyxy = xywhn_to_xyxy(boxes_xywhn, width=width, height=height)
    reconstructed_xywhn = xyxy_to_xywhn(boxes_xyxy, width=width, height=height)

    np.testing.assert_allclose(reconstructed_xywhn, boxes_xywhn, rtol=1e-6, atol=1e-6)


def test_clip_boxes_xyxy_clips_out_of_bounds_coordinates() -> None:
    boxes = np.array(
        [
            [-5.0, -10.0, 120.0, 95.0],
            [10.0, 15.0, 200.0, 150.0],
        ],
        dtype=np.float32,
    )

    clipped = clip_boxes_xyxy(boxes, width=100, height=80)

    expected = np.array(
        [
            [0.0, 0.0, 100.0, 80.0],
            [10.0, 15.0, 100.0, 80.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(clipped, expected)


def test_box_area_xyxy_clamps_negative_extent_to_zero() -> None:
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 5.0],
            [5.0, 5.0, 3.0, 7.0],
        ],
        dtype=np.float32,
    )

    areas = box_area_xyxy(boxes)

    np.testing.assert_allclose(areas, np.array([50.0, 0.0], dtype=np.float32))


def test_best_iou_match_returns_best_pair_indices() -> None:
    pred_boxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [10.0, 10.0, 20.0, 20.0],
        ],
        dtype=np.float32,
    )
    gt_boxes = np.array(
        [
            [12.0, 12.0, 18.0, 18.0],
            [1.0, 1.0, 9.0, 9.0],
        ],
        dtype=np.float32,
    )

    best_iou, pred_index, gt_index = best_iou_match(pred_boxes, gt_boxes)

    np.testing.assert_allclose(best_iou, 64.0 / 100.0)
    assert pred_index == 0
    assert gt_index == 1
