"""Smoke test for frozen detector inference on a dataset image and rendered crop."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.box_utils import best_iou_match
from env.crop_utils import CropState, clip_crop_state, map_boxes_to_crop, render_crop
from env.dataset import YoloDetectionDataset
from env.detector import DetectorPredictions, FrozenDetector


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to inspect. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Dataset sample index to inspect.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional inference device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold passed to FrozenDetector.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.45,
        help="IoU threshold passed to FrozenDetector NMS.",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=100,
        help="Maximum detections returned per image.",
    )
    parser.add_argument(
        "--output-size",
        nargs=2,
        type=int,
        default=(256, 256),
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered crop size for the crop-level smoke test.",
    )
    parser.add_argument(
        "--crop-scale",
        type=float,
        default=0.5,
        help="Normalized crop scale used for the rendered crop smoke test.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the detector smoke test."""

    args = parse_args()
    dataset = YoloDetectionDataset(dataset_root=args.dataset_root, split=args.split, load_images=True)
    if len(dataset) == 0:
        raise RuntimeError("The requested dataset split is empty.")
    if args.index < 0 or args.index >= len(dataset):
        raise IndexError(f"Index {args.index} is out of range for a split of length {len(dataset)}.")

    detector = FrozenDetector(
        model_path=args.model_path,
        device=args.device,
        conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
        max_detections=args.max_detections,
    )

    sample = dataset[args.index]
    image = sample["image"]
    if image is None:
        raise RuntimeError("Dataset sample did not include a loaded PIL image.")

    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Requested split: {args.split}")
    print(f"Resolved split: {dataset.split}")
    print(f"Sample index: {args.index}")
    print(f"Image id: {sample['image_id']}")
    print(f"Image size: {sample['width']}x{sample['height']}")
    print(f"GT boxes: {int(sample['boxes_xyxy'].shape[0])}")
    print(f"Model path: {detector.model_path}")

    full_predictions = detector.predict_image(image)
    _print_prediction_summary(
        label="full_image",
        predictions=full_predictions,
        gt_boxes=sample["boxes_xyxy"],
    )

    crop_state = _choose_crop_state(sample, crop_scale=args.crop_scale)
    crop_image, crop_metadata = render_crop(
        image,
        crop_state,
        output_size=(int(args.output_size[0]), int(args.output_size[1])),
    )
    crop_gt_boxes = map_boxes_to_crop(sample["boxes_xyxy"], crop_metadata)
    crop_predictions = detector.predict_image(crop_image)

    print(
        "crop_render: "
        f"state=(center_x={crop_state.center_x:.3f}, center_y={crop_state.center_y:.3f}, scale={crop_state.scale:.3f}) "
        f"crop_xyxy_full={crop_metadata['crop_xyxy_full']} "
        f"crop_size_full={crop_metadata['crop_width_full']}x{crop_metadata['crop_height_full']} "
        f"rendered_size={crop_metadata['resize_width']}x{crop_metadata['resize_height']} "
        f"crop_gt_boxes={int(crop_gt_boxes.shape[0])}"
    )
    _print_prediction_summary(
        label="crop_image",
        predictions=crop_predictions,
        gt_boxes=crop_gt_boxes,
    )
    return 0


def _choose_crop_state(sample: dict[str, object], crop_scale: float) -> CropState:
    """Choose a deterministic crop centered on the first GT box when available."""

    boxes_xyxy = np.asarray(sample["boxes_xyxy"], dtype=np.float32)
    width = float(sample["width"])
    height = float(sample["height"])

    if boxes_xyxy.shape[0] > 0:
        first_box = boxes_xyxy[0]
        center_x = float((first_box[0] + first_box[2]) / 2.0 / width)
        center_y = float((first_box[1] + first_box[3]) / 2.0 / height)
    else:
        center_x = 0.5
        center_y = 0.5

    return clip_crop_state(CropState(center_x=center_x, center_y=center_y, scale=float(crop_scale)))


def _print_prediction_summary(
    label: str,
    predictions: DetectorPredictions,
    gt_boxes: np.ndarray,
) -> None:
    """Print a compact summary for standardized detector predictions."""

    scores = predictions["scores"]
    boxes_xyxy = predictions["boxes_xyxy"]

    num_detections = int(boxes_xyxy.shape[0])
    if num_detections == 0:
        top_score_text = "n/a"
        top_box_text = "n/a"
    else:
        top_index = int(np.argmax(scores))
        top_score_text = f"{float(scores[top_index]):.4f}"
        top_box_text = _format_box(boxes_xyxy[top_index])

    best_iou, pred_index, gt_index = best_iou_match(boxes_xyxy, gt_boxes)
    print(
        f"{label}: "
        f"detections={num_detections} "
        f"top_score={top_score_text} "
        f"top_box={top_box_text} "
        f"best_iou={best_iou:.4f} "
        f"matched_pred_index={pred_index} "
        f"matched_gt_index={gt_index}"
    )


def _format_box(box_xyxy: np.ndarray) -> str:
    """Format a single ``xyxy`` box for human-readable logs."""

    return "[" + ", ".join(f"{float(value):.1f}" for value in box_xyxy.tolist()) + "]"


if __name__ == "__main__":
    raise SystemExit(main())
