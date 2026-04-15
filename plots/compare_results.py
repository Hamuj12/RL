"""Matplotlib helpers for report-ready policy comparison figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DPI = 200


@dataclass(frozen=True, slots=True)
class PolicyAggregate:
    """Plot-ready aggregate metrics for one policy."""

    policy_name: str
    mean_episode_return: float
    mean_final_best_iou: float
    mean_steps: float
    mean_normalized_cumulative_processed_area: float
    success_rate_at_iou_threshold: float

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "PolicyAggregate":
        """Build one aggregate row from a JSON/CSV-like mapping."""

        return cls(
            policy_name=str(values["policy_name"]),
            mean_episode_return=float(values["mean_episode_return"]),
            mean_final_best_iou=float(values["mean_final_best_iou"]),
            mean_steps=float(values["mean_steps"]),
            mean_normalized_cumulative_processed_area=float(
                values["mean_normalized_cumulative_processed_area"]
            ),
            success_rate_at_iou_threshold=float(values["success_rate_at_iou_threshold"]),
        )

    def to_row(self) -> dict[str, float | str]:
        """Convert the aggregate back into a CSV/JSON-friendly row."""

        return {
            "policy_name": self.policy_name,
            "mean_episode_return": float(self.mean_episode_return),
            "mean_final_best_iou": float(self.mean_final_best_iou),
            "mean_steps": float(self.mean_steps),
            "mean_normalized_cumulative_processed_area": float(
                self.mean_normalized_cumulative_processed_area
            ),
            "success_rate_at_iou_threshold": float(self.success_rate_at_iou_threshold),
        }


def save_comparison_plots(
    rows: Sequence[PolicyAggregate | Mapping[str, Any]],
    *,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save the required comparison plots into ``output_dir``."""

    aggregates = _coerce_rows(rows)
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {
        "iou_vs_area": output_path / "iou_vs_area.png",
        "success_rate_bar": output_path / "success_rate_bar.png",
        "metric_summary": output_path / "metric_summary.png",
    }
    save_iou_vs_area_plot(aggregates, output_path=paths["iou_vs_area"])
    save_success_rate_bar(aggregates, output_path=paths["success_rate_bar"])
    save_metric_summary(aggregates, output_path=paths["metric_summary"])
    return paths


def save_iou_vs_area_plot(
    rows: Sequence[PolicyAggregate | Mapping[str, Any]],
    *,
    output_path: str | Path,
) -> Path:
    """Plot mean final IoU against normalized processed area."""

    aggregates = _coerce_rows(rows)
    resolved_path = _resolve_output_path(output_path)
    colors = _color_cycle()

    x_values = np.asarray(
        [row.mean_normalized_cumulative_processed_area for row in aggregates],
        dtype=np.float64,
    )
    y_values = np.asarray([row.mean_final_best_iou for row in aggregates], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    for index, row in enumerate(aggregates):
        color = colors[index % len(colors)]
        ax.scatter(
            row.mean_normalized_cumulative_processed_area,
            row.mean_final_best_iou,
            s=85,
            color=color,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
        ax.annotate(
            row.policy_name,
            (
                row.mean_normalized_cumulative_processed_area,
                row.mean_final_best_iou,
            ),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    x_padding = _axis_padding(x_values)
    y_padding = _axis_padding(y_values)
    ax.set_title("Policy IoU vs processed area")
    ax.set_xlabel("Mean normalized cumulative processed area")
    ax.set_ylabel("Mean final best IoU")
    ax.set_xlim(float(x_values.min() - x_padding), float(x_values.max() + x_padding))
    ax.set_ylim(
        max(0.0, float(y_values.min() - y_padding)),
        min(1.02, float(y_values.max() + y_padding)),
    )
    ax.grid(True, alpha=0.3, zorder=0)

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def save_success_rate_bar(
    rows: Sequence[PolicyAggregate | Mapping[str, Any]],
    *,
    output_path: str | Path,
) -> Path:
    """Save a bar chart for success rate at the configured IoU threshold."""

    aggregates = _coerce_rows(rows)
    resolved_path = _resolve_output_path(output_path)
    policy_names = [row.policy_name for row in aggregates]
    success_rates = [row.success_rate_at_iou_threshold for row in aggregates]
    colors = [color for _, color in zip(policy_names, _cycled_colors(len(policy_names)), strict=True)]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    bars = ax.bar(policy_names, success_rates, color=colors)
    _annotate_bars(ax, bars, success_rates, value_format="{:.3f}")

    ax.set_title("Success rate by policy")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=15)

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def save_metric_summary(
    rows: Sequence[PolicyAggregate | Mapping[str, Any]],
    *,
    output_path: str | Path,
) -> Path:
    """Save a single summary figure for IoU, steps, and processed area."""

    aggregates = _coerce_rows(rows)
    resolved_path = _resolve_output_path(output_path)
    policy_names = [row.policy_name for row in aggregates]
    colors = [color for _, color in zip(policy_names, _cycled_colors(len(policy_names)), strict=True)]

    metric_specs = (
        ("Mean final best IoU", [row.mean_final_best_iou for row in aggregates], (0.0, 1.05), "{:.3f}"),
        ("Mean steps", [row.mean_steps for row in aggregates], None, "{:.2f}"),
        (
            "Mean normalized processed area",
            [row.mean_normalized_cumulative_processed_area for row in aggregates],
            None,
            "{:.3f}",
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), constrained_layout=True)
    for ax, (title, values, y_limits, value_format) in zip(axes, metric_specs, strict=True):
        bars = ax.bar(policy_names, values, color=colors)
        _annotate_bars(ax, bars, values, value_format=value_format)
        ax.set_title(title)
        ax.set_xlabel("Policy")
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=18)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        else:
            upper_bound = max(values) if values else 1.0
            ax.set_ylim(0.0, upper_bound * 1.15 if upper_bound > 0.0 else 1.0)

    fig.savefig(resolved_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_path


def _coerce_rows(rows: Sequence[PolicyAggregate | Mapping[str, Any]]) -> list[PolicyAggregate]:
    aggregates = [
        row if isinstance(row, PolicyAggregate) else PolicyAggregate.from_mapping(row)
        for row in rows
    ]
    if not aggregates:
        raise ValueError("At least one policy aggregate row is required.")
    return aggregates


def _resolve_output_path(output_path: str | Path) -> Path:
    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    return resolved_path


def _annotate_bars(
    ax: Any,
    bars: Sequence[Any],
    values: Sequence[float],
    *,
    value_format: str,
) -> None:
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + (bar.get_width() / 2.0),
            float(bar.get_height()),
            value_format.format(value),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
            clip_on=False,
        )


def _color_cycle() -> list[str]:
    colors = list(plt.rcParams["axes.prop_cycle"].by_key().get("color", ()))
    return colors or ["C0", "C1", "C2", "C3", "C4"]


def _cycled_colors(count: int) -> list[str]:
    colors = _color_cycle()
    return [colors[index % len(colors)] for index in range(count)]


def _axis_padding(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.1
    span = float(values.max() - values.min())
    if span == 0.0:
        return max(0.05, abs(float(values[0])) * 0.1 + 0.05)
    return span * 0.12


__all__ = [
    "PolicyAggregate",
    "save_comparison_plots",
    "save_iou_vs_area_plot",
    "save_metric_summary",
    "save_success_rate_bar",
]
