"""Bounding-box conversion and IoU utilities.

Coordinate conventions:

- ``xywhn``: YOLO-style normalized boxes in ``[x_center, y_center, width, height]``.
- ``xyxy``: absolute pixel boxes in ``[x1, y1, x2, y2]``.

The functions in this module use NumPy arrays as the primary input and output
format and handle empty inputs without raising exceptions.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _as_boxes_array(boxes: np.ndarray | list[list[float]] | list[tuple[float, float, float, float]]) -> np.ndarray:
    """Convert input boxes to a 2D ``(N, 4)`` float32 NumPy array."""
    array = np.asarray(boxes, dtype=np.float32)

    if array.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    if array.ndim == 1:
        if array.shape[0] != 4:
            raise ValueError(f"Expected boxes with 4 values, got shape {array.shape}.")
        return array.reshape(1, 4)

    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"Expected boxes with shape (N, 4), got shape {array.shape}.")

    return array.astype(np.float32, copy=False)


def xywhn_to_xyxy(boxes_xywhn: np.ndarray, width: int | float, height: int | float) -> np.ndarray:
    """Convert normalized YOLO ``xywh`` boxes to absolute pixel ``xyxy`` boxes."""
    boxes = _as_boxes_array(boxes_xywhn)
    if boxes.shape[0] == 0:
        return boxes.copy()

    width = float(width)
    height = float(height)

    x_center = boxes[:, 0] * width
    y_center = boxes[:, 1] * height
    box_width = boxes[:, 2] * width
    box_height = boxes[:, 3] * height

    x1 = x_center - (box_width / 2.0)
    y1 = y_center - (box_height / 2.0)
    x2 = x_center + (box_width / 2.0)
    y2 = y_center + (box_height / 2.0)

    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32, copy=False)


def xyxy_to_xywhn(boxes_xyxy: np.ndarray, width: int | float, height: int | float) -> np.ndarray:
    """Convert absolute pixel ``xyxy`` boxes to normalized YOLO ``xywh`` boxes."""
    boxes = _as_boxes_array(boxes_xyxy)
    if boxes.shape[0] == 0:
        return boxes.copy()

    width = float(width)
    height = float(height)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    x_center = ((x1 + x2) / 2.0) / width
    y_center = ((y1 + y2) / 2.0) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    return np.stack([x_center, y_center, box_width, box_height], axis=1).astype(
        np.float32, copy=False
    )


def clip_boxes_xyxy(boxes_xyxy: np.ndarray, width: int | float, height: int | float) -> np.ndarray:
    """Clip absolute pixel ``xyxy`` boxes to image bounds."""
    boxes = _as_boxes_array(boxes_xyxy).copy()
    if boxes.shape[0] == 0:
        return boxes

    width = float(width)
    height = float(height)

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, height)
    return boxes


def box_area_xyxy(boxes_xyxy: np.ndarray) -> np.ndarray:
    """Compute the area for each absolute pixel ``xyxy`` box."""
    boxes = _as_boxes_array(boxes_xyxy)
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    widths = np.clip(boxes[:, 2] - boxes[:, 0], a_min=0.0, a_max=None)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], a_min=0.0, a_max=None)
    return (widths * heights).astype(np.float32, copy=False)


def pairwise_iou(boxes_a_xyxy: np.ndarray, boxes_b_xyxy: np.ndarray) -> np.ndarray:
    """Compute the pairwise IoU matrix between two sets of ``xyxy`` boxes."""
    boxes_a = _as_boxes_array(boxes_a_xyxy)
    boxes_b = _as_boxes_array(boxes_b_xyxy)

    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection_wh = np.clip(bottom_right - top_left, a_min=0.0, a_max=None)
    intersection_area = intersection_wh[..., 0] * intersection_wh[..., 1]

    areas_a = box_area_xyxy(boxes_a)[:, None]
    areas_b = box_area_xyxy(boxes_b)[None, :]
    union_area = areas_a + areas_b - intersection_area

    iou = np.zeros_like(intersection_area, dtype=np.float32)
    valid_union = union_area > 0.0
    iou[valid_union] = intersection_area[valid_union] / union_area[valid_union]
    return iou.astype(np.float32, copy=False)


def best_iou_match(pred_boxes_xyxy: np.ndarray, gt_boxes_xyxy: np.ndarray) -> Tuple[float, int, int]:
    """Return the highest IoU and the corresponding prediction and GT indices."""
    pred_boxes = _as_boxes_array(pred_boxes_xyxy)
    gt_boxes = _as_boxes_array(gt_boxes_xyxy)

    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return 0.0, -1, -1

    iou_matrix = pairwise_iou(pred_boxes, gt_boxes)
    flat_index = int(np.argmax(iou_matrix))
    pred_index, gt_index = np.unravel_index(flat_index, iou_matrix.shape)

    return float(iou_matrix[pred_index, gt_index]), int(pred_index), int(gt_index)
