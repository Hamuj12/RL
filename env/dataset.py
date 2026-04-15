"""Dataset utilities for YOLO-format detection data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class YoloDetectionDataset:
    """Load a YOLO-format detection dataset split from disk.

    The expected directory layout is:

    - ``dataset_root/images/{train,val,test}``
    - ``dataset_root/labels/{train,val,test}``

    Label files are expected to contain one object per line in standard YOLO
    detection format:

    ``class_id x_center y_center width height``

    Coordinates are parsed into both normalized ``xywh`` and absolute pixel
    ``xyxy`` formats. Missing or empty label files are treated as images with
    zero annotations.
    """

    _PUBLIC_TO_DIR_SPLIT = {
        "train": "train",
        "valid": "val",
        "val": "val",
        "test": "test",
    }
    _DIR_TO_PUBLIC_SPLIT = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }
    _IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

    def __init__(self, dataset_root: str | Path, split: str, load_images: bool = True) -> None:
        """Initialize the dataset for a given split.

        Args:
            dataset_root: Root directory containing ``images`` and ``labels``.
            split: Requested split name. Supports ``train``, ``valid``, ``val``,
                and ``test``.
            load_images: If ``True``, ``__getitem__`` returns a loaded PIL image.
                Otherwise the ``image`` field is ``None``.
        """
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split = self.normalize_split(split)
        self.directory_split = self._PUBLIC_TO_DIR_SPLIT[self.split]
        self.load_images = load_images

        self.images_dir = self.dataset_root / "images" / self.directory_split
        self.labels_dir = self.dataset_root / "labels" / self.directory_split

        if not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"Image split directory does not exist for split '{split}': {self.images_dir}"
            )
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(
                f"Label split directory does not exist for split '{split}': {self.labels_dir}"
            )

        self.image_paths = sorted(
            path
            for path in self.images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self._IMAGE_SUFFIXES
        )

    @classmethod
    def normalize_split(cls, split: str) -> str:
        """Normalize a user-provided split name to the public API form."""
        normalized = split.strip().lower()
        if normalized not in cls._PUBLIC_TO_DIR_SPLIT:
            valid_splits = ", ".join(sorted({"train", "valid", "test"}))
            raise ValueError(f"Unsupported split '{split}'. Expected one of: {valid_splits}.")
        return cls._DIR_TO_PUBLIC_SPLIT[cls._PUBLIC_TO_DIR_SPLIT[normalized]]

    def __len__(self) -> int:
        """Return the number of images in the split."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a sample dictionary for the given index."""
        image_path = self.image_paths[index]
        image_id = image_path.stem
        label_path = self.labels_dir / f"{image_id}.txt"

        with Image.open(image_path) as img:
            width, height = img.size
            image = img.convert("RGB").copy() if self.load_images else None

        classes, boxes_xywhn = self._read_label_file(label_path)
        boxes_xyxy = self._xywhn_to_xyxy(boxes_xywhn, width=width, height=height)

        return {
            "image_path": str(image_path),
            "image_id": image_id,
            "split": self.split,
            "width": width,
            "height": height,
            "image": image,
            "boxes_xywhn": boxes_xywhn,
            "boxes_xyxy": boxes_xyxy,
            "classes": classes,
        }

    def _read_label_file(self, label_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Read a YOLO label file into class ids and normalized boxes."""
        if not label_path.exists() or label_path.stat().st_size == 0:
            return self._empty_classes(), self._empty_boxes()

        classes: list[int] = []
        boxes_xywhn: list[list[float]] = []

        with label_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid YOLO annotation in {label_path} at line {line_number}: {line!r}"
                    )

                class_id = int(float(parts[0]))
                x_center, y_center, box_width, box_height = (float(value) for value in parts[1:])

                classes.append(class_id)
                boxes_xywhn.append([x_center, y_center, box_width, box_height])

        if not boxes_xywhn:
            return self._empty_classes(), self._empty_boxes()

        return (
            np.asarray(classes, dtype=np.int64),
            np.asarray(boxes_xywhn, dtype=np.float32),
        )

    @staticmethod
    def _xywhn_to_xyxy(boxes_xywhn: np.ndarray, width: int, height: int) -> np.ndarray:
        """Convert normalized YOLO ``xywh`` boxes into absolute pixel ``xyxy``."""
        if boxes_xywhn.size == 0:
            return np.zeros((0, 4), dtype=np.float32)

        x_center = boxes_xywhn[:, 0] * width
        y_center = boxes_xywhn[:, 1] * height
        box_width = boxes_xywhn[:, 2] * width
        box_height = boxes_xywhn[:, 3] * height

        x1 = x_center - (box_width / 2.0)
        y1 = y_center - (box_height / 2.0)
        x2 = x_center + (box_width / 2.0)
        y2 = y_center + (box_height / 2.0)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32, copy=False)
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0.0, float(width))
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0.0, float(height))
        return boxes_xyxy

    @staticmethod
    def _empty_classes() -> np.ndarray:
        """Create an empty classes array with the expected dtype."""
        return np.zeros((0,), dtype=np.int64)

    @staticmethod
    def _empty_boxes() -> np.ndarray:
        """Create an empty boxes array with the expected shape and dtype."""
        return np.zeros((0, 4), dtype=np.float32)
