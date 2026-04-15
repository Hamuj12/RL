"""Small smoke test for the YOLO-format detection dataset loader."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
        "--num-samples",
        type=int,
        default=5,
        help="Number of samples to inspect for the smoke test summary.",
    )
    parser.add_argument(
        "--no-load-images",
        action="store_true",
        help="Skip loading PIL images and only read metadata and labels.",
    )
    return parser.parse_args()


def verify_split_exists(dataset_root: Path, split: str) -> None:
    """Verify that the requested split exists on disk."""
    public_split = YoloDetectionDataset.normalize_split(split)
    split_dir = YoloDetectionDataset._PUBLIC_TO_DIR_SPLIT[public_split]

    images_dir = dataset_root / "images" / split_dir
    labels_dir = dataset_root / "labels" / split_dir

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory for split '{split}': {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory for split '{split}': {labels_dir}")


def main() -> int:
    """Run the dataset smoke test."""
    args = parse_args()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    verify_split_exists(dataset_root, args.split)

    dataset = YoloDetectionDataset(
        dataset_root=dataset_root,
        split=args.split,
        load_images=not args.no_load_images,
    )
    print(f"Dataset root: {dataset_root}")
    print(f"Requested split: {args.split}")
    print(f"Resolved split: {dataset.split}")
    print(f"Dataset length: {len(dataset)}")

    num_to_inspect = min(args.num_samples, len(dataset))
    if num_to_inspect == 0:
        print("No samples available for inspection.")
        return 0

    box_counts: list[int] = []
    for index in range(num_to_inspect):
        sample = dataset[index]
        num_boxes = int(sample["classes"].shape[0])
        box_counts.append(num_boxes)
        print(
            f"[{index}] image_id={sample['image_id']} "
            f"size={sample['width']}x{sample['height']} "
            f"boxes={num_boxes}"
        )

    counts = np.asarray(box_counts, dtype=np.float32)
    print(
        "Summary over inspected samples: "
        f"min_boxes={int(counts.min())} "
        f"max_boxes={int(counts.max())} "
        f"mean_boxes={counts.mean():.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
