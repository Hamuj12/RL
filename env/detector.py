"""Frozen detector wrappers for RL-facing image inference.

This module standardizes detector outputs into NumPy arrays so later RL code
does not need to know anything about a detector-specific API. The v1 backend is
Ultralytics YOLO when the ``ultralytics`` package is available in the active
Python environment.

Dependency assumptions:

- The active environment must provide ``ultralytics`` and its runtime
  dependencies for the default backend.
- ``model_path`` is required. It may be a local weights path or another model
  identifier understood by the active backend.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Protocol, TypedDict

import numpy as np
from PIL import Image

from env.box_utils import clip_boxes_xyxy


class DetectorPredictions(TypedDict):
    """Standardized detector predictions for a single image."""

    boxes_xyxy: np.ndarray
    scores: np.ndarray
    classes: np.ndarray


class _DetectorBackend(Protocol):
    """Minimal backend contract used by ``FrozenDetector``."""

    def predict_image(self, image: Image.Image) -> DetectorPredictions:
        """Run inference on a single PIL image and return standardized outputs."""


class FrozenDetector:
    """Frozen object detector wrapper with a small, stable inference API."""

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
    ) -> None:
        self.model_path = _normalize_model_path(model_path)
        self.device = device
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)

        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError(
                f"conf_threshold must be between 0 and 1, got {self.conf_threshold}."
            )
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be between 0 and 1, got {self.iou_threshold}.")
        if self.max_detections < 1:
            raise ValueError(f"max_detections must be positive, got {self.max_detections}.")

        self._backend = _build_backend(
            model_path=self.model_path,
            device=self.device,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
        )

    def predict_image(self, image: Image.Image) -> DetectorPredictions:
        """Run frozen inference on a single PIL image."""

        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected a PIL image, got {type(image)!r}.")

        rgb_image = image if image.mode == "RGB" else image.convert("RGB")
        return self._backend.predict_image(rgb_image)


class _UltralyticsBackend:
    """Ultralytics YOLO-backed implementation of the standardized detector API."""

    def __init__(
        self,
        model_path: str,
        device: str | None,
        conf_threshold: float,
        iou_threshold: float,
        max_detections: int,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "FrozenDetector requires the 'ultralytics' package for the default backend."
            ) from exc

        try:
            self._model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load detector backend from model_path={model_path!r}."
            ) from exc

        underlying_model = getattr(self._model, "model", None)
        if underlying_model is not None and hasattr(underlying_model, "eval"):
            underlying_model.eval()

        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections

    def predict_image(self, image: Image.Image) -> DetectorPredictions:
        """Run Ultralytics YOLO inference and convert outputs to the repo schema."""

        with _torch_inference_mode():
            results = self._model.predict(
                source=image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                device=self.device,
                verbose=False,
            )

        if not results:
            return _empty_predictions()

        return _standardize_ultralytics_result(
            result=results[0],
            image_width=image.width,
            image_height=image.height,
        )


def _build_backend(
    model_path: str,
    device: str | None,
    conf_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> _DetectorBackend:
    """Construct the active detector backend.

    Keeping backend selection here makes future detector swaps local to this
    module while preserving the public ``FrozenDetector`` API.
    """

    return _UltralyticsBackend(
        model_path=model_path,
        device=device,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )


def _standardize_ultralytics_result(
    result: Any,
    image_width: int,
    image_height: int,
) -> DetectorPredictions:
    """Convert an Ultralytics result object into repo-standard NumPy arrays."""

    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return _empty_predictions()

    boxes_xyxy = _to_numpy(getattr(boxes, "xyxy", None), dtype=np.float32)
    if boxes_xyxy.size == 0:
        return _empty_predictions()

    if boxes_xyxy.ndim == 1:
        boxes_xyxy = boxes_xyxy.reshape(1, 4)

    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise RuntimeError(
            "Detector backend returned boxes with an unexpected shape: "
            f"{boxes_xyxy.shape}."
        )

    scores = _to_numpy(getattr(boxes, "conf", None), dtype=np.float32).reshape(-1)
    classes = _to_numpy(getattr(boxes, "cls", None), dtype=np.int64).reshape(-1)

    if not (boxes_xyxy.shape[0] == scores.shape[0] == classes.shape[0]):
        raise RuntimeError(
            "Detector backend returned mismatched output lengths for boxes, scores, and classes."
        )

    boxes_xyxy = clip_boxes_xyxy(boxes_xyxy, width=image_width, height=image_height)
    return {
        "boxes_xyxy": boxes_xyxy.astype(np.float32, copy=False),
        "scores": scores.astype(np.float32, copy=False),
        "classes": classes.astype(np.int64, copy=False),
    }


def _to_numpy(value: Any, dtype: np.dtype[Any]) -> np.ndarray:
    """Convert tensors or array-like values into a NumPy array."""

    if value is None:
        return np.zeros((0,), dtype=dtype)

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()

    return np.asarray(value, dtype=dtype)


def _empty_predictions() -> DetectorPredictions:
    """Return empty detector outputs with stable shapes and dtypes."""

    return {
        "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "classes": np.zeros((0,), dtype=np.int64),
    }


def _normalize_model_path(model_path: str | Path) -> str:
    """Normalize a user-provided model path or backend model identifier."""

    path_text = str(model_path).strip()
    if not path_text:
        raise ValueError(
            "FrozenDetector requires a non-empty model_path. "
            "Pass it explicitly from CLI or config."
        )

    expanded_path = Path(path_text).expanduser()
    if expanded_path.exists():
        return str(expanded_path.resolve())

    if any(separator in path_text for separator in ("/", "\\")) or path_text.startswith("."):
        raise FileNotFoundError(f"Detector model path does not exist: {expanded_path}")

    return path_text


def _torch_inference_mode() -> Any:
    """Use PyTorch inference mode when torch is available."""

    try:
        import torch
    except ImportError:
        return nullcontext()

    return torch.inference_mode()


__all__ = ["DetectorPredictions", "FrozenDetector"]
