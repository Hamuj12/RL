"""Matplotlib helpers for the final report-ready analysis package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import numpy as np


DEFAULT_DPI = 200
BASELINE_COLOR = "#1f4e79"
PPO_COLOR = "#d95f02"
LOW_LAMBDA_COLOR = "#c43c39"
REWARD_COLOR = "#2b8a3e"
TEXT_COLOR = "#1f2933"
GRID_ALPHA = 0.26


@dataclass(frozen=True, slots=True)
class FinalAnalysisRow:
    """Normalized aggregate metrics for one final-analysis table row."""

    policy_label: str
    policy_name: str
    category: str
    mean_final_best_iou: float
    success_rate_at_iou_threshold: float
    mean_steps: float
    mean_normalized_cumulative_processed_area: float
    mean_episode_return: float
    mean_top_score_final: float
    mean_runtime_seconds: float
    mean_detector_calls: float
    lambda_cost: float | None = None
    reward_variant: str | None = None
    checkpoint_path: str | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FinalAnalysisRow":
        return cls(
            policy_label=str(values["policy_label"]),
            policy_name=str(values["policy_name"]),
            category=str(values["category"]),
            mean_final_best_iou=float(values["mean_final_best_iou"]),
            success_rate_at_iou_threshold=float(values["success_rate_at_iou_threshold"]),
            mean_steps=float(values["mean_steps"]),
            mean_normalized_cumulative_processed_area=float(
                values["mean_normalized_cumulative_processed_area"]
            ),
            mean_episode_return=float(values["mean_episode_return"]),
            mean_top_score_final=float(values["mean_top_score_final"]),
            mean_runtime_seconds=float(values["mean_runtime_seconds"]),
            mean_detector_calls=float(values["mean_detector_calls"]),
            lambda_cost=(
                None if values.get("lambda_cost") in (None, "") else float(values["lambda_cost"])
            ),
            reward_variant=(
                None
                if values.get("reward_variant") in (None, "")
                else str(values["reward_variant"])
            ),
            checkpoint_path=(
                None
                if values.get("checkpoint_path") in (None, "")
                else str(values["checkpoint_path"])
            ),
        )

    def to_row(self) -> dict[str, Any]:
        return {
            "policy_label": self.policy_label,
            "policy_name": self.policy_name,
            "category": self.category,
            "lambda_cost": self.lambda_cost,
            "reward_variant": self.reward_variant,
            "checkpoint_path": self.checkpoint_path,
            "mean_final_best_iou": self.mean_final_best_iou,
            "success_rate_at_iou_threshold": self.success_rate_at_iou_threshold,
            "mean_steps": self.mean_steps,
            "mean_normalized_cumulative_processed_area": (
                self.mean_normalized_cumulative_processed_area
            ),
            "mean_episode_return": self.mean_episode_return,
            "mean_top_score_final": self.mean_top_score_final,
            "mean_runtime_seconds": self.mean_runtime_seconds,
            "mean_detector_calls": self.mean_detector_calls,
        }


def save_tradeoff_iou_vs_area(
    rows: Sequence[FinalAnalysisRow | Mapping[str, Any]],
    *,
    output_path: str | Path,
) -> Path:
    """Plot the final IoU/processed-area tradeoff across major policies."""

    aggregates = _coerce_rows(rows)
    resolved_output_path = _resolve_output_path(output_path)
    full_frame = _find_row(aggregates, "full_frame_stop")
    fig, ax = plt.subplots(figsize=(9.6, 6.2), constrained_layout=True)

    for index, row in enumerate(aggregates):
        color, marker = _style_for_row(row)
        point_size = 170 if _is_featured_row(row) else 115
        ax.scatter(
            row.mean_normalized_cumulative_processed_area,
            row.mean_final_best_iou,
            s=point_size,
            color=color,
            marker=marker,
            edgecolors="black",
            linewidths=0.7,
            zorder=3,
        )
        ax.annotate(
            row.policy_label,
            (
                row.mean_normalized_cumulative_processed_area,
                row.mean_final_best_iou,
            ),
            xytext=(8, 5 if index % 2 == 0 else -12),
            textcoords="offset points",
            fontsize=9,
            color=TEXT_COLOR,
        )

    if full_frame is not None:
        ax.axvline(
            full_frame.mean_normalized_cumulative_processed_area,
            color=BASELINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            alpha=0.55,
        )
        ax.axhline(
            full_frame.mean_final_best_iou,
            color=BASELINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            alpha=0.55,
        )
        ax.text(
            full_frame.mean_normalized_cumulative_processed_area + 0.03,
            full_frame.mean_final_best_iou + 0.004,
            "Full-frame reference",
            fontsize=9,
            color=BASELINE_COLOR,
        )

    x_values = np.asarray(
        [row.mean_normalized_cumulative_processed_area for row in aggregates],
        dtype=np.float64,
    )
    y_values = np.asarray([row.mean_final_best_iou for row in aggregates], dtype=np.float64)
    x_padding = _axis_padding(x_values)
    y_padding = _axis_padding(y_values)

    ax.set_title("IoU vs processed-area tradeoff")
    ax.set_xlabel("Mean normalized cumulative processed area")
    ax.set_ylabel("Mean final best IoU")
    ax.set_xlim(float(x_values.min() - x_padding), float(x_values.max() + x_padding))
    ax.set_ylim(
        max(0.0, float(y_values.min() - y_padding)),
        min(1.02, float(y_values.max() + y_padding)),
    )
    ax.grid(True, alpha=GRID_ALPHA, zorder=0)

    _add_category_legend(ax)
    fig.savefig(resolved_output_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def save_lambda_tradeoff(
    rows: Sequence[FinalAnalysisRow | Mapping[str, Any]],
    *,
    output_path: str | Path,
    full_frame_reference: FinalAnalysisRow | Mapping[str, Any] | None = None,
) -> Path:
    """Plot PPO behavior across lambda_cost values."""

    aggregates = sorted(
        (
            row if isinstance(row, FinalAnalysisRow) else FinalAnalysisRow.from_mapping(row)
            for row in rows
        ),
        key=lambda row: float(row.lambda_cost or 0.0),
    )
    if not aggregates:
        raise ValueError("save_lambda_tradeoff requires at least one lambda row.")

    reference = None
    if full_frame_reference is not None:
        reference = (
            full_frame_reference
            if isinstance(full_frame_reference, FinalAnalysisRow)
            else FinalAnalysisRow.from_mapping(full_frame_reference)
        )

    resolved_output_path = _resolve_output_path(output_path)
    lambda_values = np.asarray([float(row.lambda_cost or 0.0) for row in aggregates], dtype=np.float64)

    metric_specs = (
        (
            "Localization",
            "Mean final best IoU",
            [row.mean_final_best_iou for row in aggregates],
            (0.0, 1.02),
            PPO_COLOR,
        ),
        (
            "Actions",
            "Mean steps",
            [row.mean_steps for row in aggregates],
            None,
            LOW_LAMBDA_COLOR,
        ),
        (
            "Cost",
            "Mean normalized processed area",
            [row.mean_normalized_cumulative_processed_area for row in aggregates],
            None,
            BASELINE_COLOR,
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), constrained_layout=True)
    for ax, (title, ylabel, values, y_limits, color) in zip(axes, metric_specs, strict=True):
        ax.plot(lambda_values, values, color=color, marker="o", linewidth=2.4, zorder=3)
        ax.scatter(lambda_values, values, s=80, color=color, edgecolors="black", linewidths=0.7, zorder=4)
        for lambda_cost, value in zip(lambda_values, values, strict=True):
            ax.text(
                float(lambda_cost),
                float(value),
                _format_point_label(value),
                fontsize=8,
                ha="center",
                va="bottom",
            )
        if reference is not None:
            reference_value = _reference_value_for_metric(reference, ylabel)
            ax.axhline(
                reference_value,
                color=BASELINE_COLOR,
                linestyle="--",
                linewidth=1.4,
                alpha=0.55,
            )
        ax.set_title(title)
        ax.set_xlabel("lambda_cost")
        ax.set_ylabel(ylabel)
        ax.set_xticks(lambda_values)
        ax.set_xticklabels([_format_lambda(value) for value in lambda_values])
        ax.grid(True, alpha=GRID_ALPHA)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        else:
            upper_bound = max(values) if values else 1.0
            ax.set_ylim(0.0, upper_bound * 1.12 if upper_bound > 0.0 else 1.0)

    best_row = max(aggregates, key=lambda row: row.mean_final_best_iou)
    low_lambda_row = min(aggregates, key=lambda row: float(row.lambda_cost or 0.0))
    high_lambda_row = max(aggregates, key=lambda row: float(row.lambda_cost or 0.0))
    axes[0].annotate(
        "small IoU lift",
        xy=(float(best_row.lambda_cost or 0.0), best_row.mean_final_best_iou),
        xytext=(22, 16),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": PPO_COLOR, "linewidth": 1.2},
        color=PPO_COLOR,
        fontsize=9,
    )
    axes[1].annotate(
        "over-acting",
        xy=(float(low_lambda_row.lambda_cost or 0.0), low_lambda_row.mean_steps),
        xytext=(10, -32),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": LOW_LAMBDA_COLOR, "linewidth": 1.2},
        color=LOW_LAMBDA_COLOR,
        fontsize=9,
    )
    axes[1].annotate(
        "collapse to stop",
        xy=(float(high_lambda_row.lambda_cost or 0.0), high_lambda_row.mean_steps),
        xytext=(-82, 18),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": BASELINE_COLOR, "linewidth": 1.2},
        color=BASELINE_COLOR,
        fontsize=9,
    )

    fig.suptitle("Lambda sweep: only lambda=0.10 buys a useful extra action", fontsize=14)
    fig.savefig(resolved_output_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def save_runtime_cost_comparison(
    rows: Sequence[FinalAnalysisRow | Mapping[str, Any]],
    *,
    output_path: str | Path,
) -> Path:
    """Compare full-frame YOLO against the best PPO checkpoint."""

    aggregates = _coerce_rows(rows)
    if len(aggregates) != 2:
        raise ValueError("save_runtime_cost_comparison expects exactly two rows.")

    resolved_output_path = _resolve_output_path(output_path)
    labels = [row.policy_label for row in aggregates]
    colors = [BASELINE_COLOR, PPO_COLOR]
    metric_specs = (
        ("Runtime / episode (s)", [row.mean_runtime_seconds for row in aggregates], "{:.3f}"),
        ("Detector calls / episode", [row.mean_detector_calls for row in aggregates], "{:.2f}"),
        (
            "Processed area / episode",
            [row.mean_normalized_cumulative_processed_area for row in aggregates],
            "{:.3f}",
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), constrained_layout=True)
    for ax, (title, values, value_format) in zip(axes, metric_specs, strict=True):
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + (bar.get_width() / 2.0),
                float(bar.get_height()),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=GRID_ALPHA)
        upper_bound = max(values) if values else 1.0
        ax.set_ylim(0.0, upper_bound * 1.18 if upper_bound > 0.0 else 1.0)
        ax.tick_params(axis="x", rotation=10)

    iou_gain = aggregates[1].mean_final_best_iou - aggregates[0].mean_final_best_iou
    fig.suptitle(
        f"PPO vs full-frame YOLO: +{iou_gain:.3f} IoU with modest extra work",
        fontsize=14,
    )
    fig.savefig(resolved_output_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def save_rollout_comparison_figure(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path,
    title: str,
    subtitle: str,
) -> Path:
    """Assemble per-policy rollout artifacts into a report-ready comparison figure."""

    if not rollouts:
        raise ValueError("save_rollout_comparison_figure requires at least one rollout.")

    resolved_output_path = _resolve_output_path(output_path)
    fig = plt.figure(
        figsize=(16.5, max(5.0, 4.9 * len(rollouts))),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(len(rollouts), 3, width_ratios=(1.0, 1.28, 0.72))

    for row_index, rollout in enumerate(rollouts):
        summary = _coerce_rollout_summary(rollout["summary"])
        overview_ax = fig.add_subplot(grid[row_index, 0])
        strip_ax = fig.add_subplot(grid[row_index, 1])
        text_ax = fig.add_subplot(grid[row_index, 2])

        _show_png(overview_ax, rollout["full_image_overview"])
        _show_png(strip_ax, rollout["step_strip"])
        text_ax.axis("off")
        text_ax.text(
            0.0,
            1.0,
            str(rollout["label"]),
            fontsize=13,
            fontweight="bold",
            color=TEXT_COLOR,
            va="top",
        )
        text_ax.text(
            0.0,
            0.88,
            "\n".join(
                [
                    f"Actions: {_action_sequence(summary)}",
                    f"Initial IoU: {float(summary['initial_state']['best_iou']):.3f}",
                    f"Final IoU: {_final_step_value(summary, 'best_iou'):.3f}",
                    f"Final confidence: {_final_step_value(summary, 'top_score'):.3f}",
                    (
                        "Processed area: "
                        f"{_final_step_value(summary, 'normalized_cumulative_processed_area'):.3f}"
                    ),
                    f"Detector calls: {_rollout_detector_calls(summary)}",
                    f"Steps taken: {int(summary['num_steps'])}",
                ]
            ),
            fontsize=10,
            color=TEXT_COLOR,
            va="top",
            linespacing=1.45,
        )
        if rollout.get("note"):
            text_ax.text(
                0.0,
                0.30,
                str(rollout["note"]),
                fontsize=10,
                color=str(rollout.get("note_color", PPO_COLOR)),
                va="top",
                wrap=True,
            )

    first_summary = _coerce_rollout_summary(rollouts[0]["summary"])
    fig.suptitle(
        f"{title}\n{subtitle}\nImage {first_summary['image_id']} (dataset index {int(first_summary['dataset_index'])})",
        fontsize=14,
    )
    fig.savefig(resolved_output_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def save_step_metrics_comparison(
    *,
    baseline_rollout: Mapping[str, Any],
    ppo_rollout: Mapping[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    """Plot IoU and confidence vs step for the success-case comparison."""

    baseline_summary = _coerce_rollout_summary(baseline_rollout)
    ppo_summary = _coerce_rollout_summary(ppo_rollout)
    resolved_output_path = _resolve_output_path(output_path)

    baseline_steps = _series_from_rollout(baseline_summary)
    ppo_steps = _series_from_rollout(ppo_summary)
    xticks = sorted(set(baseline_steps["x"]) | set(ppo_steps["x"]))

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), constrained_layout=True, sharex=True)
    plot_specs = (
        ("IoU", "best_iou", axes[0], (0.0, 1.02)),
        ("Confidence", "top_score", axes[1], (0.0, 1.02)),
    )

    for label, key, ax, y_limits in plot_specs:
        ax.plot(
            baseline_steps["x"],
            baseline_steps[key],
            color=BASELINE_COLOR,
            marker="s",
            linewidth=2.2,
            label="Full-frame YOLO",
        )
        ax.plot(
            ppo_steps["x"],
            ppo_steps[key],
            color=PPO_COLOR,
            marker="o",
            linewidth=2.4,
            label="PPO lambda=0.10",
        )
        for x_value, value, action in zip(ppo_steps["x"], ppo_steps[key], ppo_steps["actions"], strict=True):
            ax.text(
                float(x_value),
                float(value),
                action,
                fontsize=8,
                ha="center",
                va="bottom",
                color=PPO_COLOR,
            )
        ax.set_ylabel(label)
        ax.set_ylim(*y_limits)
        ax.grid(True, alpha=GRID_ALPHA)
        ax.legend(loc="lower right")

    axes[1].set_xlabel("Step")
    axes[1].set_xticks(xticks)

    ppo_final_iou = _final_step_value(ppo_summary, "best_iou")
    baseline_final_iou = _final_step_value(baseline_summary, "best_iou")
    fig.suptitle(
        f"{title}\nPPO final IoU {ppo_final_iou:.3f} vs full-frame {baseline_final_iou:.3f}",
        fontsize=14,
    )
    fig.savefig(resolved_output_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def _coerce_rows(rows: Sequence[FinalAnalysisRow | Mapping[str, Any]]) -> list[FinalAnalysisRow]:
    aggregates = [
        row if isinstance(row, FinalAnalysisRow) else FinalAnalysisRow.from_mapping(row)
        for row in rows
    ]
    if not aggregates:
        raise ValueError("At least one final-analysis row is required.")
    return aggregates


def _style_for_row(row: FinalAnalysisRow) -> tuple[str, str]:
    if row.policy_name == "full_frame_stop":
        return BASELINE_COLOR, "s"
    if row.category == "lambda":
        if row.lambda_cost is not None and row.lambda_cost < 0.1:
            return LOW_LAMBDA_COLOR, "o"
        return PPO_COLOR, "o"
    if row.category == "reward":
        return REWARD_COLOR, "^"
    if row.category == "baseline":
        return BASELINE_COLOR, "D"
    return "#4b5563", "o"


def _is_featured_row(row: FinalAnalysisRow) -> bool:
    return row.policy_name == "full_frame_stop" or (
        row.category == "lambda" and row.lambda_cost is not None and abs(row.lambda_cost - 0.1) < 1e-9
    )


def _find_row(rows: Sequence[FinalAnalysisRow], policy_name: str) -> FinalAnalysisRow | None:
    for row in rows:
        if row.policy_name == policy_name:
            return row
    return None


def _axis_padding(values: np.ndarray) -> float:
    spread = float(values.max() - values.min())
    if spread <= 0.0:
        baseline = abs(float(values.max())) if values.size else 1.0
        return max(0.02, 0.1 * baseline)
    return max(0.02, spread * 0.08)


def _resolve_output_path(output_path: str | Path) -> Path:
    resolved_output_path = Path(output_path).expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    return resolved_output_path


def _format_lambda(value: float) -> str:
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def _format_point_label(value: float) -> str:
    if value >= 10.0:
        return f"{value:.1f}"
    return f"{value:.3f}" if value <= 1.2 else f"{value:.2f}"


def _reference_value_for_metric(reference: FinalAnalysisRow, ylabel: str) -> float:
    if ylabel == "Mean final best IoU":
        return reference.mean_final_best_iou
    if ylabel == "Mean steps":
        return reference.mean_steps
    return reference.mean_normalized_cumulative_processed_area


def _add_category_legend(ax: Axes) -> None:
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="white",
            markerfacecolor=BASELINE_COLOR,
            markeredgecolor="black",
            markersize=8,
            linestyle="None",
            label="Baselines",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="white",
            markerfacecolor=PPO_COLOR,
            markeredgecolor="black",
            markersize=8,
            linestyle="None",
            label="Lambda sweep",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="white",
            markerfacecolor=REWARD_COLOR,
            markeredgecolor="black",
            markersize=8,
            linestyle="None",
            label="Reward variants",
        ),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)


def _show_png(ax: Axes, image_path: str | Path) -> None:
    ax.imshow(mpimg.imread(str(Path(image_path).expanduser().resolve())))
    ax.axis("off")


def _coerce_rollout_summary(payload: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        return dict(payload)
    path = Path(payload).expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def _action_sequence(summary: Mapping[str, Any]) -> str:
    steps = summary.get("steps", [])
    if not steps:
        return "reset"
    return " -> ".join(str(step["action"]) for step in steps)


def _final_step_value(summary: Mapping[str, Any], key: str) -> float:
    final_step = summary.get("final_step") or summary.get("initial_state") or {}
    return float(final_step.get(key, 0.0))


def _rollout_detector_calls(summary: Mapping[str, Any]) -> int:
    steps = list(summary.get("steps", []))
    if not steps:
        return 1
    final_step = steps[-1]
    if bool(final_step.get("terminated", False)) and not bool(final_step.get("truncated", False)):
        return len(steps)
    return len(steps) + 1


def _series_from_rollout(summary: Mapping[str, Any]) -> dict[str, list[Any]]:
    initial_state = dict(summary["initial_state"])
    steps = [dict(step) for step in summary.get("steps", [])]
    x_values = [int(initial_state["step_index"])]
    best_ious = [float(initial_state["best_iou"])]
    top_scores = [float(initial_state["top_score"])]
    actions = [str(initial_state["action"])]

    for step in steps:
        x_values.append(int(step["step_index"]))
        best_ious.append(float(step["best_iou"]))
        top_scores.append(float(step["top_score"]))
        actions.append(str(step["action"]))

    return {
        "x": x_values,
        "best_iou": best_ious,
        "top_score": top_scores,
        "actions": actions,
    }


__all__ = [
    "FinalAnalysisRow",
    "save_lambda_tradeoff",
    "save_rollout_comparison_figure",
    "save_runtime_cost_comparison",
    "save_step_metrics_comparison",
    "save_tradeoff_iou_vs_area",
]
