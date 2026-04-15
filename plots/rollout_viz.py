"""Reusable rollout visualization helpers for NBV debugging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


DEFAULT_DPI = 200


@dataclass(slots=True)
class RolloutStepRecord:
    """Plot-ready snapshot for one rollout step after an action is applied."""

    step_index: int
    action_name: str
    reward: float
    best_iou: float
    top_score: float
    crop_area: float
    cumulative_processed_area: float
    normalized_cumulative_processed_area: float
    terminated: bool
    truncated: bool
    crop_xyxy_full: tuple[int, int, int, int]
    crop_image: np.ndarray
    gt_boxes_xyxy_crop: np.ndarray
    pred_boxes_xyxy_crop: np.ndarray
    pred_scores: np.ndarray

    @classmethod
    def from_render_info(
        cls,
        *,
        render: Mapping[str, Any],
        info: Mapping[str, Any],
    ) -> "RolloutStepRecord":
        """Build a normalized step record from env ``render()`` and ``info`` data."""

        crop_xyxy_full = tuple(int(value) for value in render["crop_xyxy_full"])
        return cls(
            step_index=int(info["step_index"]),
            action_name=str(info["action_name"]),
            reward=float(info.get("reward", render.get("reward", 0.0))),
            best_iou=float(info.get("best_iou", render["best_iou"])),
            top_score=float(info.get("top_score", render["top_score"])),
            crop_area=float(info.get("crop_area", render["crop_area"])),
            cumulative_processed_area=float(
                info.get(
                    "cumulative_processed_area",
                    render["cumulative_processed_area"],
                )
            ),
            normalized_cumulative_processed_area=float(
                info.get(
                    "normalized_cumulative_processed_area",
                    render["normalized_cumulative_processed_area"],
                )
            ),
            terminated=bool(info.get("terminated", render["terminated"])),
            truncated=bool(info.get("truncated", render["truncated"])),
            crop_xyxy_full=crop_xyxy_full,
            crop_image=_as_image_array(render["crop_image"]),
            gt_boxes_xyxy_crop=_as_boxes_array(render.get("gt_boxes_xyxy_crop", ())),
            pred_boxes_xyxy_crop=_as_boxes_array(render.get("pred_boxes_xyxy_crop", ())),
            pred_scores=np.asarray(render.get("pred_scores", ()), dtype=np.float32).reshape(-1),
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert the step into a JSON-serializable summary record."""

        return {
            "step_index": int(self.step_index),
            "action": self.action_name,
            "reward": float(self.reward),
            "best_iou": float(self.best_iou),
            "top_score": float(self.top_score),
            "crop_area": float(self.crop_area),
            "cumulative_processed_area": float(self.cumulative_processed_area),
            "normalized_cumulative_processed_area": float(
                self.normalized_cumulative_processed_area
            ),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "crop_xyxy_full": [int(value) for value in self.crop_xyxy_full],
            "num_gt_boxes_crop": int(self.gt_boxes_xyxy_crop.shape[0]),
            "num_pred_boxes": int(self.pred_boxes_xyxy_crop.shape[0]),
        }


def save_rollout_artifacts(
    *,
    full_image: Image.Image | np.ndarray,
    gt_boxes_xyxy_full: np.ndarray | Sequence[Sequence[float]],
    steps: Sequence[RolloutStepRecord],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save the three required rollout figures into ``output_dir``."""

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {
        "full_image_overview": output_path / "full_image_overview.png",
        "step_strip": output_path / "step_strip.png",
        "metrics_plot": output_path / "metrics_plot.png",
    }
    save_full_image_overview(
        full_image=full_image,
        gt_boxes_xyxy_full=gt_boxes_xyxy_full,
        steps=steps,
        output_path=paths["full_image_overview"],
    )
    save_step_strip(steps=steps, output_path=paths["step_strip"])
    save_metrics_plot(steps=steps, output_path=paths["metrics_plot"])
    return paths


def save_full_image_overview(
    *,
    full_image: Image.Image | np.ndarray,
    gt_boxes_xyxy_full: np.ndarray | Sequence[Sequence[float]],
    steps: Sequence[RolloutStepRecord],
    output_path: str | Path,
) -> Path:
    """Render the full image, GT boxes, and each step crop rectangle."""

    image_array = _as_image_array(full_image)
    gt_boxes = _as_boxes_array(gt_boxes_xyxy_full)
    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    height, width = image_array.shape[:2]
    figsize = _scaled_figure_size(width=width, height=height, base=9.0)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.imshow(image_array)
    ax.set_title("Full image overview")
    ax.axis("off")

    colors = _color_cycle()
    _draw_boxes(
        ax,
        gt_boxes,
        color=colors[0],
        linewidth=2.2,
        label="GT boxes",
    )

    for index, step in enumerate(steps):
        color = colors[(index + 1) % len(colors)]
        x1, y1, x2, y2 = step.crop_xyxy_full
        ax.add_patch(
            Rectangle(
                (x1, y1),
                max(0.0, x2 - x1),
                max(0.0, y2 - y1),
                fill=False,
                linewidth=2.4,
                edgecolor=color,
                label=f"step {step.step_index}: {step.action_name}",
            )
        )
        ax.text(
            x1 + 4.0,
            y1 + 12.0,
            f"{step.step_index}: {step.action_name}",
            color=color,
            fontsize=9,
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
        )

    if gt_boxes.shape[0] > 0 or steps:
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def save_step_strip(
    *,
    steps: Sequence[RolloutStepRecord],
    output_path: str | Path,
) -> Path:
    """Render one strip of crop images with crop-local GT and predictions."""

    if not steps:
        raise ValueError("save_step_strip requires at least one rollout step.")

    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    num_steps = len(steps)
    fig_width = max(4.5 * num_steps, 5.0)
    fig, axes = plt.subplots(
        1,
        num_steps,
        figsize=(fig_width, 5.0),
        squeeze=False,
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).reshape(-1)
    colors = _color_cycle()
    gt_color = colors[0]
    pred_color = colors[1 % len(colors)]

    for axis_index, (ax, step) in enumerate(zip(axes_flat, steps, strict=True)):
        ax.imshow(step.crop_image)
        _draw_boxes(
            ax,
            step.gt_boxes_xyxy_crop,
            color=gt_color,
            linewidth=2.0,
            label="GT boxes" if axis_index == 0 else None,
        )
        _draw_boxes(
            ax,
            step.pred_boxes_xyxy_crop,
            color=pred_color,
            linewidth=1.8,
            linestyle="--",
            label="Pred boxes" if axis_index == 0 else None,
        )
        ax.set_title(f"Step {step.step_index}: {step.action_name}", fontsize=10)
        ax.text(
            0.02,
            0.98,
            (
                f"IoU={step.best_iou:.3f}\n"
                f"Score={step.top_score:.3f}\n"
                f"Area={step.crop_area:.3f}\n"
                f"CumArea={step.cumulative_processed_area:.3f}"
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0},
        )
        ax.axis("off")

    legend_handles, legend_labels = axes_flat[0].get_legend_handles_labels()
    if legend_handles:
        axes_flat[0].legend(legend_handles, legend_labels, loc="lower right", fontsize=8)

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def save_metrics_plot(
    *,
    steps: Sequence[RolloutStepRecord],
    output_path: str | Path,
) -> Path:
    """Plot best IoU and top score against step index."""

    if not steps:
        raise ValueError("save_metrics_plot requires at least one rollout step.")

    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    step_indices = [step.step_index for step in steps]
    best_ious = [step.best_iou for step in steps]
    top_scores = [step.top_score for step in steps]
    metric_max = max(max(best_ious), max(top_scores), 1.0)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    ax.plot(step_indices, best_ious, marker="o", linewidth=2.0, label="best_iou")
    ax.plot(step_indices, top_scores, marker="s", linewidth=2.0, label="top_score")
    ax.set_title("Rollout metrics")
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_xticks(step_indices)
    ax.set_ylim(0.0, min(1.05, metric_max + 0.05))
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def _draw_boxes(
    ax: Axes,
    boxes_xyxy: np.ndarray | Sequence[Sequence[float]],
    *,
    color: str,
    linewidth: float,
    linestyle: str = "-",
    label: str | None = None,
) -> None:
    """Draw one set of ``xyxy`` boxes on an axis."""

    boxes = _as_boxes_array(boxes_xyxy)
    if boxes.shape[0] == 0:
        return

    for box_index, box in enumerate(boxes):
        x1, y1, x2, y2 = (float(value) for value in box)
        ax.add_patch(
            Rectangle(
                (x1, y1),
                max(0.0, x2 - x1),
                max(0.0, y2 - y1),
                fill=False,
                edgecolor=color,
                linewidth=linewidth,
                linestyle=linestyle,
                label=label if box_index == 0 else None,
            )
        )


def _as_boxes_array(
    boxes_xyxy: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Coerce boxes into a ``(N, 4)`` float32 array."""

    array = np.asarray(boxes_xyxy, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return array.reshape(-1, 4)


def _as_image_array(image: Image.Image | np.ndarray | Any) -> np.ndarray:
    """Coerce a PIL image or array into an RGB ``uint8`` array."""

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    return array.astype(np.uint8, copy=False)


def _color_cycle() -> list[str]:
    """Return the active Matplotlib categorical color cycle."""

    colors = list(plt.rcParams["axes.prop_cycle"].by_key().get("color", ()))
    return colors or ["C0", "C1", "C2", "C3", "C4"]


def _scaled_figure_size(*, width: int, height: int, base: float) -> tuple[float, float]:
    """Scale figure size to roughly preserve the source image aspect ratio."""

    longest_edge = float(max(width, height, 1))
    return (
        max(4.0, base * (float(width) / longest_edge)),
        max(4.0, base * (float(height) / longest_edge)),
    )


__all__ = [
    "RolloutStepRecord",
    "save_full_image_overview",
    "save_metrics_plot",
    "save_rollout_artifacts",
    "save_step_strip",
]
