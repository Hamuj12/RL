"""Smoke test for crop rendering and crop-state transitions on a real dataset sample."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.crop_utils import CropState, apply_discrete_action, init_crop_state, map_boxes_to_crop, render_crop
from env.dataset import YoloDetectionDataset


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
        "--output-size",
        nargs=2,
        type=int,
        default=(256, 256),
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered crop size passed to the detector-facing observation.",
    )
    return parser.parse_args()


def _format_state(crop_state: CropState) -> str:
    """Format crop state values for human-readable logs."""

    return (
        f"(center_x={crop_state.center_x:.3f}, "
        f"center_y={crop_state.center_y:.3f}, "
        f"scale={crop_state.scale:.3f})"
    )


def main() -> int:
    """Run the crop rendering smoke test."""

    args = parse_args()
    dataset = YoloDetectionDataset(dataset_root=args.dataset_root, split=args.split, load_images=True)
    if len(dataset) == 0:
        raise RuntimeError("The requested dataset split is empty.")
    if args.index < 0 or args.index >= len(dataset):
        raise IndexError(f"Index {args.index} is out of range for a split of length {len(dataset)}.")

    sample = dataset[args.index]
    image = sample["image"]
    if image is None:
        raise RuntimeError("Dataset sample did not include a loaded PIL image.")

    output_size = (int(args.output_size[0]), int(args.output_size[1]))
    action_sequence = ["zoom_in", "right", "down", "zoom_in"]
    crop_state = init_crop_state()

    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Requested split: {args.split}")
    print(f"Resolved split: {dataset.split}")
    print(f"Sample index: {args.index}")
    print(f"Image id: {sample['image_id']}")
    print(f"Image size: {sample['width']}x{sample['height']}")
    print(f"Original boxes: {int(sample['boxes_xyxy'].shape[0])}")
    print(f"Output size: {output_size[0]}x{output_size[1]}")

    step_actions = ["init", *action_sequence]
    for step_index, action_name in enumerate(step_actions):
        if action_name != "init":
            crop_state = apply_discrete_action(crop_state, action_name)

        _, metadata = render_crop(image, crop_state, output_size=output_size)
        mapped_boxes = map_boxes_to_crop(sample["boxes_xyxy"], metadata)
        print(
            f"[{step_index}] action={action_name} "
            f"state={_format_state(crop_state)} "
            f"crop_xyxy_full={metadata['crop_xyxy_full']} "
            f"mapped_boxes={mapped_boxes.shape[0]}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
