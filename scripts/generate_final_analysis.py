"""Generate the final report-ready analysis figures, tables, and metadata."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.dataset import YoloDetectionDataset
from env.nbv_env import (
    DEFAULT_STOP_BONUS,
    DEFAULT_STOP_IOU_THRESHOLD,
    ImageSpaceNBVEnv,
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
    REWARD_MODE_SIGNED_DELTA,
    REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
)
from evaluation.baselines import PolicyContext, build_baseline_policies, reset_policy, select_action
from evaluation.evaluate_policy import evaluate_policy
from plots.final_analysis import (
    FinalAnalysisRow,
    save_lambda_tradeoff,
    save_rollout_comparison_figure,
    save_runtime_cost_comparison,
    save_step_metrics_comparison,
    save_tradeoff_iou_vs_area,
)
from plots.rollout_viz import RolloutStepRecord, save_rollout_artifacts
from policies.ppo_train import load_ppo_policy_adapter


DEFAULT_POLICY_COMPARE_DIR = REPO_ROOT / "tmp_policy_compare"
DEFAULT_LAMBDA_SWEEP_DIR = REPO_ROOT / "lambda_sweep_current_positive_delta"
DEFAULT_REWARD_ABLATION_DIR = REPO_ROOT / "reward_ablation"
DEFAULT_OUTPUT_SIZE = (256, 256)
DEFAULT_NUM_EPISODES = 100
DEFAULT_MAX_STEPS = 5
DEFAULT_SUCCESS_IOU_THRESHOLD = 0.5
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_LAMBDA_VALUES = (0.02, 0.05, 0.1, 0.2)


@dataclass(frozen=True, slots=True)
class AnalysisRunSpec:
    """One policy/checkpoint included in the final table and plots."""

    slug: str
    policy_label: str
    policy_name: str
    category: str
    policy_kind: str
    reward_mode: str
    lambda_cost: float
    baseline_name: str | None = None
    checkpoint_path: str | None = None
    reward_variant: str | None = None
    source_summary_path: str | None = None
    source_episode_results_path: str | None = None

    def request_payload(self, *, args: argparse.Namespace, fixed_indices: list[int]) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "policy_label": self.policy_label,
            "policy_name": self.policy_name,
            "policy_kind": self.policy_kind,
            "baseline_name": self.baseline_name,
            "checkpoint_path": self.checkpoint_path,
            "reward_mode": self.reward_mode,
            "reward_variant": self.reward_variant,
            "lambda_cost": float(self.lambda_cost),
            "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
            "split": YoloDetectionDataset.normalize_split(args.split),
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "num_episodes": int(args.num_episodes),
            "max_steps": int(args.max_steps),
            "output_size": [int(value) for value in tuple(args.output_size)],
            "conf_threshold": float(args.conf_threshold),
            "success_iou_threshold": float(args.success_iou_threshold),
            "stop_iou_threshold": float(args.stop_iou_threshold),
            "stop_bonus": float(args.stop_bonus),
            "seed": int(args.seed),
            "device": args.device,
            "ppo_device": str(args.ppo_device),
            "fixed_indices": [int(index) for index in fixed_indices],
        }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the final-analysis workflow."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="Directory for the final artifacts.")
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="valid",
        help="Dataset split used by the cached evaluation artifacts.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--policy-compare-dir",
        default=str(DEFAULT_POLICY_COMPARE_DIR),
        help="Directory containing comparison_summary.json from baseline comparison.",
    )
    parser.add_argument(
        "--lambda-sweep-dir",
        default=str(DEFAULT_LAMBDA_SWEEP_DIR),
        help="Directory containing lambda_sweep_summary.json.",
    )
    parser.add_argument(
        "--reward-ablation-dir",
        default=str(DEFAULT_REWARD_ABLATION_DIR),
        help="Directory containing reward_ablation_summary.json.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=DEFAULT_NUM_EPISODES,
        help="Number of fixed evaluation episodes to reuse or refresh.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum number of actions before truncation.",
    )
    parser.add_argument(
        "--output-size",
        nargs=2,
        type=int,
        default=DEFAULT_OUTPUT_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered crop size passed to the environment.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="Confidence threshold passed to the detector.",
    )
    parser.add_argument(
        "--success-iou-threshold",
        type=float,
        default=DEFAULT_SUCCESS_IOU_THRESHOLD,
        help="IoU threshold used for the success-rate summary.",
    )
    parser.add_argument(
        "--stop-iou-threshold",
        type=float,
        default=DEFAULT_STOP_IOU_THRESHOLD,
        help="IoU threshold required for the stop bonus reward variant.",
    )
    parser.add_argument(
        "--stop-bonus",
        type=float,
        default=DEFAULT_STOP_BONUS,
        help="Stop bonus used by the stop-bonus reward variant.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional detector device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--ppo-device",
        default="auto",
        help="Device passed when loading PPO checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--success-index",
        type=int,
        default=None,
        help="Optional explicit dataset index for the PPO success-case rollout.",
    )
    parser.add_argument(
        "--failure-index",
        type=int,
        default=None,
        help="Optional explicit dataset index for the low-lambda failure-case rollout.",
    )
    return parser.parse_args()


def main() -> int:
    """Generate all final-analysis artifacts in one pass."""

    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_summaries = _load_source_summaries(args)
    fixed_indices = _resolve_fixed_indices(args=args, source_summaries=source_summaries)
    run_specs = _build_run_specs(source_summaries)
    refreshed_rows = _refresh_analysis_rows(
        args=args,
        output_dir=output_dir,
        fixed_indices=fixed_indices,
        run_specs=run_specs,
    )

    final_rows = [FinalAnalysisRow.from_mapping(row) for row in refreshed_rows]
    final_rows_by_label = {row.policy_label: row for row in final_rows}

    final_results_table_path = _write_final_results_table(
        rows=final_rows,
        output_path=output_dir / "final_results_table.csv",
    )
    tradeoff_path = save_tradeoff_iou_vs_area(
        final_rows,
        output_path=output_dir / "tradeoff_iou_vs_area.png",
    )
    lambda_rows = [row for row in final_rows if row.category == "lambda"]
    full_frame_row = final_rows_by_label["Full-frame YOLO"]
    lambda_tradeoff_path = save_lambda_tradeoff(
        lambda_rows,
        output_path=output_dir / "lambda_tradeoff.png",
        full_frame_reference=full_frame_row,
    )
    runtime_cost_path = save_runtime_cost_comparison(
        [
            final_rows_by_label["Full-frame YOLO"],
            final_rows_by_label["PPO lambda=0.10 (best)"],
        ],
        output_path=output_dir / "runtime_cost_comparison.png",
    )

    best_lambda_spec = next(spec for spec in run_specs if spec.slug == "ppo_lambda_0p10")
    low_lambda_spec = next(spec for spec in run_specs if spec.slug == "ppo_lambda_0p02")
    full_frame_spec = next(spec for spec in run_specs if spec.slug == "full_frame_stop")

    success_case = _select_success_case(
        args=args,
        source_summaries=source_summaries,
        best_lambda_spec=best_lambda_spec,
        full_frame_spec=full_frame_spec,
        fixed_indices=fixed_indices,
    )
    failure_case = _select_failure_case(
        args=args,
        source_summaries=source_summaries,
        best_lambda_spec=best_lambda_spec,
        low_lambda_spec=low_lambda_spec,
        full_frame_spec=full_frame_spec,
        fixed_indices=fixed_indices,
    )

    success_rollout_dir = output_dir / "rollouts" / "success_case"
    failure_rollout_dir = output_dir / "rollouts" / "failure_case"
    full_frame_success = _ensure_rollout_capture(
        args=args,
        spec=full_frame_spec,
        dataset_index=int(success_case["dataset_index"]),
        output_dir=success_rollout_dir / "full_frame_stop",
    )
    best_success = _ensure_rollout_capture(
        args=args,
        spec=best_lambda_spec,
        dataset_index=int(success_case["dataset_index"]),
        output_dir=success_rollout_dir / "ppo_lambda_0p10",
    )
    best_failure = _ensure_rollout_capture(
        args=args,
        spec=best_lambda_spec,
        dataset_index=int(failure_case["dataset_index"]),
        output_dir=failure_rollout_dir / "ppo_lambda_0p10",
    )
    low_lambda_failure = _ensure_rollout_capture(
        args=args,
        spec=low_lambda_spec,
        dataset_index=int(failure_case["dataset_index"]),
        output_dir=failure_rollout_dir / "ppo_lambda_0p02",
    )

    success_rollout_path = save_rollout_comparison_figure(
        [
            {
                "label": "Full-frame YOLO",
                "summary": full_frame_success["summary"],
                "full_image_overview": full_frame_success["artifacts"]["full_image_overview"],
                "step_strip": full_frame_success["artifacts"]["step_strip"],
                "note": (
                    "The baseline is already strong: it stops immediately after the full-frame pass "
                    "and leaves no room for extra cost."
                ),
                "note_color": "#1f4e79",
            },
            {
                "label": "PPO lambda=0.10",
                "summary": best_success["summary"],
                "full_image_overview": best_success["artifacts"]["full_image_overview"],
                "step_strip": best_success["artifacts"]["step_strip"],
                "note": (
                    "One extra zoom isolates the target and raises both IoU and confidence before "
                    "the final stop."
                ),
                "note_color": "#d95f02",
            },
        ],
        output_path=output_dir / "rollout_success_case.png",
        title="Success case: PPO uses one helpful extra action",
        subtitle=(
            f"Full-frame final IoU {float(full_frame_success['summary']['final_step']['best_iou']):.3f} vs "
            f"PPO {float(best_success['summary']['final_step']['best_iou']):.3f}"
        ),
    )
    failure_rollout_path = save_rollout_comparison_figure(
        [
            {
                "label": "PPO lambda=0.10",
                "summary": best_failure["summary"],
                "full_image_overview": best_failure["artifacts"]["full_image_overview"],
                "step_strip": best_failure["artifacts"]["step_strip"],
                "note": (
                    "The best lambda either stops immediately or takes only a small, defensible "
                    "extra action."
                ),
                "note_color": "#d95f02",
            },
            {
                "label": "PPO lambda=0.02",
                "summary": low_lambda_failure["summary"],
                "full_image_overview": low_lambda_failure["artifacts"]["full_image_overview"],
                "step_strip": low_lambda_failure["artifacts"]["step_strip"],
                "note": (
                    "Low lambda keeps zooming even after the detector loses the target, driving IoU "
                    "to zero while spending much more budget."
                ),
                "note_color": "#c43c39",
            },
        ],
        output_path=output_dir / "rollout_failure_case.png",
        title="Failure case: low lambda over-acts and loses localization",
        subtitle=(
            f"Best PPO final IoU {float(best_failure['summary']['final_step']['best_iou']):.3f} vs "
            f"lambda=0.02 {float(low_lambda_failure['summary']['final_step']['best_iou']):.3f}"
        ),
    )
    step_metrics_path = save_step_metrics_comparison(
        baseline_rollout=full_frame_success["summary"],
        ppo_rollout=best_success["summary"],
        output_path=output_dir / "step_metrics_success_case.png",
        title="Success-case step metrics",
    )

    analysis_summary_path = _write_analysis_summary(
        args=args,
        output_path=output_dir / "analysis_summary.json",
        source_summaries=source_summaries,
        run_specs=run_specs,
        final_rows=final_rows,
        final_rows_by_label=final_rows_by_label,
        success_case=success_case,
        failure_case=failure_case,
        success_rollouts={
            "full_frame_stop": full_frame_success,
            "ppo_lambda_0p10": best_success,
        },
        failure_rollouts={
            "ppo_lambda_0p10": best_failure,
            "ppo_lambda_0p02": low_lambda_failure,
        },
        output_artifacts={
            "final_results_table_csv": str(final_results_table_path),
            "tradeoff_iou_vs_area_png": str(tradeoff_path),
            "lambda_tradeoff_png": str(lambda_tradeoff_path),
            "rollout_success_case_png": str(success_rollout_path),
            "rollout_failure_case_png": str(failure_rollout_path),
            "step_metrics_success_case_png": str(step_metrics_path),
            "runtime_cost_comparison_png": str(runtime_cost_path),
        },
    )

    print("Final analysis")
    print(f"Output directory: {output_dir}")
    print(f"Saved table: {final_results_table_path}")
    print(f"Saved plot: {tradeoff_path}")
    print(f"Saved plot: {lambda_tradeoff_path}")
    print(f"Saved plot: {success_rollout_path}")
    print(f"Saved plot: {failure_rollout_path}")
    print(f"Saved plot: {step_metrics_path}")
    print(f"Saved plot: {runtime_cost_path}")
    print(f"Saved summary: {analysis_summary_path}")
    return 0


def _load_source_summaries(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    comparison_path = Path(args.policy_compare_dir).expanduser().resolve() / "comparison_summary.json"
    lambda_path = Path(args.lambda_sweep_dir).expanduser().resolve() / "lambda_sweep_summary.json"
    reward_path = Path(args.reward_ablation_dir).expanduser().resolve() / "reward_ablation_summary.json"

    return {
        "comparison": _read_json(comparison_path),
        "lambda": _read_json(lambda_path),
        "reward": _read_json(reward_path),
        "comparison_summary_path": str(comparison_path),
        "lambda_summary_path": str(lambda_path),
        "reward_summary_path": str(reward_path),
    }


def _resolve_fixed_indices(
    *,
    args: argparse.Namespace,
    source_summaries: dict[str, Any],
) -> list[int]:
    for key in ("lambda", "reward", "comparison"):
        payload = source_summaries[key]
        raw_indices = payload.get("fixed_indices")
        if raw_indices:
            fixed_indices = [int(index) for index in raw_indices]
            if len(fixed_indices) < int(args.num_episodes):
                raise ValueError(
                    f"{key} fixed index list is shorter than num_episodes={int(args.num_episodes)}."
                )
            return fixed_indices[: int(args.num_episodes)]

    dataset = YoloDetectionDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        load_images=False,
    )
    if len(dataset) == 0:
        raise RuntimeError("Final analysis requires a non-empty dataset split.")
    rng = np.random.default_rng(int(args.seed))
    indices = rng.choice(len(dataset), size=int(args.num_episodes), replace=False)
    return [int(index) for index in np.asarray(indices, dtype=np.int64).reshape(-1)]


def _build_run_specs(source_summaries: dict[str, Any]) -> list[AnalysisRunSpec]:
    comparison = source_summaries["comparison"]
    lambda_summary = source_summaries["lambda"]
    reward_summary = source_summaries["reward"]

    per_policy_outputs = comparison["artifacts"]["per_policy_outputs"]
    lambda_rows = {
        round(float(row["lambda_cost"]), 2): row
        for row in lambda_summary["rows"]
    }
    per_lambda_outputs = lambda_summary["artifacts"]["per_lambda_outputs"]
    reward_rows = {
        str(row["reward_variant"]): row
        for row in reward_summary["rows"]
    }
    per_variant_outputs = reward_summary["artifacts"]["per_variant_outputs"]

    return [
        AnalysisRunSpec(
            slug="full_frame_stop",
            policy_label="Full-frame YOLO",
            policy_name="full_frame_stop",
            category="baseline",
            policy_kind="baseline",
            baseline_name="full_frame_stop",
            reward_mode=REWARD_MODE_CURRENT_POSITIVE_DELTA,
            lambda_cost=0.1,
            source_summary_path=per_policy_outputs["full_frame_stop"]["summary_path"],
            source_episode_results_path=per_policy_outputs["full_frame_stop"]["episode_results_path"],
        ),
        AnalysisRunSpec(
            slug="greedy_top_box_policy",
            policy_label="Greedy top-box",
            policy_name="greedy_top_box_policy",
            category="baseline",
            policy_kind="baseline",
            baseline_name="greedy_top_box_policy",
            reward_mode=REWARD_MODE_CURRENT_POSITIVE_DELTA,
            lambda_cost=0.1,
            source_summary_path=per_policy_outputs["greedy_top_box_policy"]["summary_path"],
            source_episode_results_path=per_policy_outputs["greedy_top_box_policy"]["episode_results_path"],
        ),
        AnalysisRunSpec(
            slug="random_policy",
            policy_label="Random policy",
            policy_name="random_policy",
            category="baseline",
            policy_kind="baseline",
            baseline_name="random_policy",
            reward_mode=REWARD_MODE_CURRENT_POSITIVE_DELTA,
            lambda_cost=0.1,
            source_summary_path=per_policy_outputs["random_policy"]["summary_path"],
            source_episode_results_path=per_policy_outputs["random_policy"]["episode_results_path"],
        ),
        _lambda_spec(lambda_rows, per_lambda_outputs, 0.02, "PPO lambda=0.02"),
        _lambda_spec(lambda_rows, per_lambda_outputs, 0.05, "PPO lambda=0.05"),
        _lambda_spec(lambda_rows, per_lambda_outputs, 0.10, "PPO lambda=0.10 (best)", slug="ppo_lambda_0p10"),
        _lambda_spec(lambda_rows, per_lambda_outputs, 0.20, "PPO lambda=0.20"),
        _reward_spec(
            reward_rows,
            per_variant_outputs,
            REWARD_MODE_SIGNED_DELTA,
            "PPO signed delta",
        ),
        _reward_spec(
            reward_rows,
            per_variant_outputs,
            REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
            "PPO signed delta + stop bonus",
        ),
    ]


def _lambda_spec(
    lambda_rows: dict[float, dict[str, Any]],
    per_lambda_outputs: dict[str, dict[str, str]],
    lambda_cost: float,
    policy_label: str,
    *,
    slug: str | None = None,
) -> AnalysisRunSpec:
    normalized_lambda = round(float(lambda_cost), 2)
    row = lambda_rows[normalized_lambda]
    key = _format_lambda_key(normalized_lambda)
    outputs = per_lambda_outputs[key]
    spec_slug = slug or f"ppo_lambda_{key.replace('.', 'p')}"
    return AnalysisRunSpec(
        slug=spec_slug,
        policy_label=policy_label,
        policy_name=spec_slug,
        category="lambda",
        policy_kind="ppo",
        reward_mode=REWARD_MODE_CURRENT_POSITIVE_DELTA,
        lambda_cost=normalized_lambda,
        reward_variant=REWARD_MODE_CURRENT_POSITIVE_DELTA,
        checkpoint_path=str(row["checkpoint_path"]),
        source_summary_path=outputs["evaluation_summary_path"],
        source_episode_results_path=outputs["episode_results_path"],
    )


def _reward_spec(
    reward_rows: dict[str, dict[str, Any]],
    per_variant_outputs: dict[str, dict[str, str]],
    reward_variant: str,
    policy_label: str,
) -> AnalysisRunSpec:
    row = reward_rows[reward_variant]
    outputs = per_variant_outputs[reward_variant]
    return AnalysisRunSpec(
        slug=f"ppo_{reward_variant}",
        policy_label=policy_label,
        policy_name=f"ppo_{reward_variant}",
        category="reward",
        policy_kind="ppo",
        reward_mode=reward_variant,
        lambda_cost=0.1,
        reward_variant=reward_variant,
        checkpoint_path=str(row["checkpoint_path"]),
        source_summary_path=outputs["evaluation_summary_path"],
        source_episode_results_path=outputs["episode_results_path"],
    )


def _refresh_analysis_rows(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    fixed_indices: list[int],
    run_specs: list[AnalysisRunSpec],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in run_specs:
        evaluation_payload = _ensure_evaluation_with_runtime(
            args=args,
            spec=spec,
            fixed_indices=fixed_indices,
            output_dir=output_dir / "evaluations" / spec.slug,
        )
        summary = evaluation_payload["summary"]
        rows.append(
            {
                "slug": spec.slug,
                "policy_label": spec.policy_label,
                "policy_name": spec.policy_name,
                "category": spec.category,
                "lambda_cost": spec.lambda_cost,
                "reward_variant": spec.reward_variant,
                "checkpoint_path": spec.checkpoint_path,
                "source_summary_path": spec.source_summary_path,
                "source_episode_results_path": spec.source_episode_results_path,
                "refreshed_summary_path": evaluation_payload["summary_path"],
                "refreshed_episode_results_path": evaluation_payload["episode_results_path"],
                "mean_final_best_iou": float(summary["mean_final_best_iou"]),
                "success_rate_at_iou_threshold": float(summary["success_rate_at_iou_threshold"]),
                "mean_steps": float(summary["mean_steps"]),
                "mean_normalized_cumulative_processed_area": float(
                    summary["mean_normalized_cumulative_processed_area"]
                ),
                "mean_episode_return": float(summary["mean_episode_return"]),
                "mean_top_score_final": float(summary["mean_top_score_final"]),
                "mean_runtime_seconds": float(summary["mean_runtime_seconds"]),
                "mean_detector_calls": float(summary["mean_detector_calls"]),
            }
        )
    return rows


def _ensure_evaluation_with_runtime(
    *,
    args: argparse.Namespace,
    spec: AnalysisRunSpec,
    fixed_indices: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    request_path = output_dir / "evaluation_request.json"
    summary_path = output_dir / "summary.json"
    episode_results_path = output_dir / "episode_results.csv"
    expected_request = spec.request_payload(args=args, fixed_indices=fixed_indices)

    if (
        request_path.exists()
        and summary_path.exists()
        and episode_results_path.exists()
        and _read_json(request_path) == expected_request
    ):
        cached_summary = _read_json(summary_path)
        if _summary_has_required_metrics(cached_summary):
            return {
                "summary": cached_summary,
                "summary_path": str(summary_path),
                "episode_results_path": str(episode_results_path),
            }

    env_kwargs = _build_env_kwargs(args=args, reward_mode=spec.reward_mode, lambda_cost=spec.lambda_cost)
    if spec.policy_kind == "baseline":
        policies = build_baseline_policies(seed=int(args.seed))
        policy = policies[str(spec.baseline_name)]
    else:
        policy = load_ppo_policy_adapter(
            str(spec.checkpoint_path),
            deterministic=True,
            device=str(args.ppo_device),
            policy_name=spec.policy_name,
        )

    result = evaluate_policy(
        env_kwargs,
        policy,
        num_episodes=int(args.num_episodes),
        fixed_indices=fixed_indices,
        seed=int(args.seed),
        success_iou_threshold=float(args.success_iou_threshold),
        output_dir=output_dir,
        policy_name=spec.policy_name,
        env_class=ImageSpaceNBVEnv,
    )
    _write_json(request_path, expected_request)
    return {
        "summary": dict(result.summary),
        "summary_path": str(result.summary_path or summary_path),
        "episode_results_path": str(result.episode_results_path or episode_results_path),
    }


def _summary_has_required_metrics(summary: dict[str, Any]) -> bool:
    required_keys = {
        "mean_top_score_final",
        "mean_runtime_seconds",
        "mean_detector_calls",
    }
    return required_keys.issubset(summary.keys())


def _build_env_kwargs(
    *,
    args: argparse.Namespace,
    reward_mode: str,
    lambda_cost: float,
) -> dict[str, Any]:
    return {
        "dataset_root": args.dataset_root,
        "split": args.split,
        "model_path": args.model_path,
        "max_steps": int(args.max_steps),
        "output_size": (int(args.output_size[0]), int(args.output_size[1])),
        "lambda_cost": float(lambda_cost),
        "conf_threshold": float(args.conf_threshold),
        "reward_mode": str(reward_mode),
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "device": args.device,
        "seed": int(args.seed),
    }


def _select_success_case(
    *,
    args: argparse.Namespace,
    source_summaries: dict[str, Any],
    best_lambda_spec: AnalysisRunSpec,
    full_frame_spec: AnalysisRunSpec,
    fixed_indices: list[int],
) -> dict[str, Any]:
    if args.success_index is not None:
        return {
            "dataset_index": int(args.success_index),
            "selection_mode": "explicit_cli",
            "episode_index": None,
            "image_id": None,
            "iou_gain_vs_full_frame": None,
            "full_frame_final_iou": None,
            "best_ppo_final_iou": None,
        }

    full_frame_rows = _read_episode_results(Path(str(full_frame_spec.source_episode_results_path)))
    best_rows = _read_episode_results(Path(str(best_lambda_spec.source_episode_results_path)))
    candidates: list[dict[str, Any]] = []
    for episode_index, (full_frame_row, best_row) in enumerate(zip(full_frame_rows, best_rows, strict=True)):
        improvement = float(best_row["final_best_iou"]) - float(full_frame_row["final_best_iou"])
        steps_taken = float(best_row["steps_taken"])
        if improvement <= 1e-6 or steps_taken <= 1.0:
            continue
        candidates.append(
            {
                "dataset_index": int(fixed_indices[episode_index]),
                "episode_index": int(episode_index),
                "image_id": str(best_row["image_id"]),
                "selection_mode": "automatic",
                "iou_gain_vs_full_frame": float(improvement),
                "full_frame_final_iou": float(full_frame_row["final_best_iou"]),
                "best_ppo_final_iou": float(best_row["final_best_iou"]),
                "best_ppo_steps": float(best_row["steps_taken"]),
                "best_ppo_area": float(best_row["normalized_cumulative_processed_area"]),
            }
        )

    if not candidates:
        raise RuntimeError(
            "Could not find an automatic PPO success case. Pass --success-index to pick one explicitly."
        )

    return max(
        candidates,
        key=lambda candidate: (
            float(candidate["iou_gain_vs_full_frame"]),
            -float(candidate["best_ppo_area"]),
        ),
    )


def _select_failure_case(
    *,
    args: argparse.Namespace,
    source_summaries: dict[str, Any],
    best_lambda_spec: AnalysisRunSpec,
    low_lambda_spec: AnalysisRunSpec,
    full_frame_spec: AnalysisRunSpec,
    fixed_indices: list[int],
) -> dict[str, Any]:
    if args.failure_index is not None:
        return {
            "dataset_index": int(args.failure_index),
            "selection_mode": "explicit_cli",
            "episode_index": None,
            "image_id": None,
            "low_lambda_final_iou": None,
            "best_ppo_final_iou": None,
            "full_frame_final_iou": None,
        }

    full_frame_rows = _read_episode_results(Path(str(full_frame_spec.source_episode_results_path)))
    best_rows = _read_episode_results(Path(str(best_lambda_spec.source_episode_results_path)))
    low_rows = _read_episode_results(Path(str(low_lambda_spec.source_episode_results_path)))
    candidates: list[dict[str, Any]] = []
    for episode_index, (full_frame_row, best_row, low_row) in enumerate(
        zip(full_frame_rows, best_rows, low_rows, strict=True)
    ):
        low_steps = float(low_row["steps_taken"])
        low_iou = float(low_row["final_best_iou"])
        best_iou = float(best_row["final_best_iou"])
        full_frame_iou = float(full_frame_row["final_best_iou"])
        iou_gap = best_iou - low_iou
        if iou_gap < 0.15:
            continue
        if low_steps < float(args.max_steps):
            continue
        if best_iou + 1e-6 < full_frame_iou:
            continue
        candidates.append(
            {
                "dataset_index": int(fixed_indices[episode_index]),
                "episode_index": int(episode_index),
                "image_id": str(low_row["image_id"]),
                "selection_mode": "automatic",
                "iou_gap_vs_best": float(iou_gap),
                "low_lambda_final_iou": low_iou,
                "best_ppo_final_iou": best_iou,
                "full_frame_final_iou": full_frame_iou,
                "low_lambda_steps": low_steps,
                "low_lambda_area": float(low_row["normalized_cumulative_processed_area"]),
            }
        )

    if not candidates:
        raise RuntimeError(
            "Could not find an automatic low-lambda failure case. Pass --failure-index explicitly."
        )

    return max(
        candidates,
        key=lambda candidate: (
            float(candidate["iou_gap_vs_best"]),
            float(candidate["full_frame_final_iou"]),
        ),
    )


def _ensure_rollout_capture(
    *,
    args: argparse.Namespace,
    spec: AnalysisRunSpec,
    dataset_index: int,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    request_path = output_dir / "rollout_request.json"
    summary_path = output_dir / "rollout_summary.json"
    expected_request = {
        "slug": spec.slug,
        "policy_label": spec.policy_label,
        "policy_kind": spec.policy_kind,
        "baseline_name": spec.baseline_name,
        "checkpoint_path": spec.checkpoint_path,
        "dataset_index": int(dataset_index),
        "seed": int(args.seed),
        "env_kwargs": _build_env_kwargs(args=args, reward_mode=spec.reward_mode, lambda_cost=spec.lambda_cost),
        "ppo_device": str(args.ppo_device),
    }

    if request_path.exists() and summary_path.exists():
        if _read_json(request_path) == expected_request:
            summary = _read_json(summary_path)
            artifacts = summary.get("saved_files", {})
            if all(Path(str(path)).expanduser().resolve().exists() for path in artifacts.values()):
                return {
                    "summary": summary,
                    "summary_path": str(summary_path),
                    "artifacts": {
                        "full_image_overview": str(artifacts["full_image_overview"]),
                        "step_strip": str(artifacts["step_strip"]),
                        "metrics_plot": str(artifacts["metrics_plot"]),
                    },
                }

    env = ImageSpaceNBVEnv(**expected_request["env_kwargs"])
    try:
        sample = env.dataset[int(dataset_index)]
        policy = _build_policy_from_spec(spec=spec, args=args)
        rollout = _capture_rollout(
            env=env,
            policy=policy,
            dataset_index=int(dataset_index),
            seed=int(args.seed),
        )
        artifact_paths = save_rollout_artifacts(
            full_image=sample["image"],
            gt_boxes_xyxy_full=sample["boxes_xyxy"],
            steps=rollout["steps"],
            output_dir=output_dir,
        )
        summary = _build_rollout_summary(
            args=args,
            spec=spec,
            sample=sample,
            dataset_index=int(dataset_index),
            rollout=rollout,
            artifact_paths=artifact_paths,
            summary_path=summary_path,
        )
        _write_json(summary_path, summary)
        _write_json(request_path, expected_request)
        return {
            "summary": summary,
            "summary_path": str(summary_path),
            "artifacts": {
                "full_image_overview": str(artifact_paths["full_image_overview"]),
                "step_strip": str(artifact_paths["step_strip"]),
                "metrics_plot": str(artifact_paths["metrics_plot"]),
            },
        }
    finally:
        env.close()


def _build_policy_from_spec(*, spec: AnalysisRunSpec, args: argparse.Namespace) -> Any:
    if spec.policy_kind == "baseline":
        policies = build_baseline_policies(seed=int(args.seed))
        return policies[str(spec.baseline_name)]
    return load_ppo_policy_adapter(
        str(spec.checkpoint_path),
        deterministic=True,
        device=str(args.ppo_device),
        policy_name=spec.policy_name,
    )


def _capture_rollout(
    *,
    env: ImageSpaceNBVEnv,
    policy: Any,
    dataset_index: int,
    seed: int,
) -> dict[str, Any]:
    reset_policy(policy)
    observation, info = env.reset(seed=seed, options={"index": int(dataset_index)})
    render_dict = env.render()
    initial_state = _build_state_payload(info)
    steps: list[RolloutStepRecord] = []
    step_summaries: list[dict[str, Any]] = []
    action_names = tuple(getattr(env, "ACTION_NAMES", ()))

    while True:
        context = PolicyContext(
            observation=np.asarray(observation, dtype=np.float32),
            info=dict(info),
            render=render_dict,
            action_names=action_names,
            episode_index=0,
            step_index=int(info["step_index"]),
        )
        action = select_action(policy, context)
        observation, _, terminated, truncated, info = env.step(action)
        render_dict = env.render()
        step_record = RolloutStepRecord.from_render_info(render=render_dict, info=info)
        step_summary = step_record.to_summary_dict()
        step_summary["detector_calls"] = int(
            info.get("detector_calls", _infer_detector_calls_for_rollout(step_summary))
        )
        steps.append(step_record)
        step_summaries.append(step_summary)
        if terminated or truncated:
            break

    return {
        "initial_state": initial_state,
        "steps": steps,
        "step_summaries": step_summaries,
    }


def _build_rollout_summary(
    *,
    args: argparse.Namespace,
    spec: AnalysisRunSpec,
    sample: dict[str, Any],
    dataset_index: int,
    rollout: dict[str, Any],
    artifact_paths: dict[str, Path],
    summary_path: Path,
) -> dict[str, Any]:
    final_step = rollout["step_summaries"][-1] if rollout["step_summaries"] else dict(rollout["initial_state"])
    return {
        "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
        "split": str(sample["split"]),
        "dataset_index": int(dataset_index),
        "image_id": str(sample["image_id"]),
        "image_path": str(sample["image_path"]),
        "policy_label": spec.policy_label,
        "policy_name": spec.policy_name,
        "policy_kind": spec.policy_kind,
        "baseline_name": spec.baseline_name,
        "ppo_checkpoint": spec.checkpoint_path,
        "deterministic": True,
        "model_path": str(Path(args.model_path).expanduser().resolve()),
        "max_steps": int(args.max_steps),
        "reward_mode": spec.reward_mode,
        "lambda_cost": float(spec.lambda_cost),
        "reward_variant": spec.reward_variant,
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "seed": int(args.seed),
        "initial_state": dict(rollout["initial_state"]),
        "steps": [dict(step) for step in rollout["step_summaries"]],
        "num_steps": int(len(rollout["step_summaries"])),
        "final_step": dict(final_step),
        "saved_files": {
            "full_image_overview": str(artifact_paths["full_image_overview"]),
            "step_strip": str(artifact_paths["step_strip"]),
            "metrics_plot": str(artifact_paths["metrics_plot"]),
            "rollout_summary": str(summary_path.resolve()),
        },
    }


def _build_state_payload(info: dict[str, Any]) -> dict[str, Any]:
    return {
        "step_index": int(info["step_index"]),
        "action": str(info["action_name"]),
        "reward": float(info["reward"]),
        "best_iou": float(info["best_iou"]),
        "top_score": float(info["top_score"]),
        "crop_area": float(info["crop_area"]),
        "cumulative_processed_area": float(info["cumulative_processed_area"]),
        "normalized_cumulative_processed_area": float(info["normalized_cumulative_processed_area"]),
        "detector_calls": int(info.get("detector_calls", 1)),
        "terminated": bool(info["terminated"]),
        "truncated": bool(info["truncated"]),
        "crop_xyxy_full": [int(value) for value in info["crop_xyxy_full"]],
        "num_gt_boxes_crop": int(info["num_gt_boxes_crop"]),
        "num_pred_boxes": int(info["num_pred_boxes"]),
    }


def _infer_detector_calls_for_rollout(step_summary: dict[str, Any]) -> int:
    if bool(step_summary["terminated"]) and not bool(step_summary["truncated"]):
        return int(step_summary["step_index"])
    return int(step_summary["step_index"]) + 1


def _write_final_results_table(
    *,
    rows: list[FinalAnalysisRow],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "policy_label",
        "policy_name",
        "category",
        "lambda_cost",
        "reward_variant",
        "checkpoint_path",
        "mean_final_best_iou",
        "success_rate_at_iou_threshold",
        "mean_steps",
        "mean_normalized_cumulative_processed_area",
        "mean_episode_return",
        "mean_top_score_final",
        "mean_runtime_seconds",
        "mean_detector_calls",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_row())
    return output_path


def _write_analysis_summary(
    *,
    args: argparse.Namespace,
    output_path: Path,
    source_summaries: dict[str, Any],
    run_specs: list[AnalysisRunSpec],
    final_rows: list[FinalAnalysisRow],
    final_rows_by_label: dict[str, FinalAnalysisRow],
    success_case: dict[str, Any],
    failure_case: dict[str, Any],
    success_rollouts: dict[str, dict[str, Any]],
    failure_rollouts: dict[str, dict[str, Any]],
    output_artifacts: dict[str, str],
) -> Path:
    lambda_rows = [row for row in final_rows if row.category == "lambda"]
    low_lambda_row = min(lambda_rows, key=lambda row: float(row.lambda_cost or 0.0))
    high_lambda_row = max(lambda_rows, key=lambda row: float(row.lambda_cost or 0.0))
    best_lambda_row = max(lambda_rows, key=lambda row: row.mean_final_best_iou)
    full_frame_row = final_rows_by_label["Full-frame YOLO"]

    payload = {
        "config": {
            "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
            "split": YoloDetectionDataset.normalize_split(args.split),
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "output_dir": str(output_path.parent.resolve()),
            "num_episodes": int(args.num_episodes),
            "max_steps": int(args.max_steps),
            "output_size": [int(value) for value in tuple(args.output_size)],
            "conf_threshold": float(args.conf_threshold),
            "success_iou_threshold": float(args.success_iou_threshold),
            "stop_iou_threshold": float(args.stop_iou_threshold),
            "stop_bonus": float(args.stop_bonus),
            "seed": int(args.seed),
            "device": args.device,
            "ppo_device": str(args.ppo_device),
        },
        "source_artifacts": {
            "comparison_summary_json": str(source_summaries["comparison_summary_path"]),
            "lambda_sweep_summary_json": str(source_summaries["lambda_summary_path"]),
            "reward_ablation_summary_json": str(source_summaries["reward_summary_path"]),
        },
        "selected_runs": [
            {
                "slug": spec.slug,
                "policy_label": spec.policy_label,
                "policy_name": spec.policy_name,
                "category": spec.category,
                "policy_kind": spec.policy_kind,
                "baseline_name": spec.baseline_name,
                "checkpoint_path": spec.checkpoint_path,
                "reward_mode": spec.reward_mode,
                "reward_variant": spec.reward_variant,
                "lambda_cost": float(spec.lambda_cost),
                "source_summary_path": spec.source_summary_path,
                "source_episode_results_path": spec.source_episode_results_path,
            }
            for spec in run_specs
        ],
        "final_rows": [row.to_row() for row in final_rows],
        "story_points": {
            "full_frame_is_strong": {
                "mean_final_best_iou": float(full_frame_row.mean_final_best_iou),
                "mean_steps": float(full_frame_row.mean_steps),
                "mean_normalized_cumulative_processed_area": float(
                    full_frame_row.mean_normalized_cumulative_processed_area
                ),
            },
            "best_lambda_small_gain": {
                "lambda_cost": float(best_lambda_row.lambda_cost or 0.0),
                "iou_gain_vs_full_frame": float(
                    best_lambda_row.mean_final_best_iou - full_frame_row.mean_final_best_iou
                ),
                "extra_detector_calls_vs_full_frame": float(
                    best_lambda_row.mean_detector_calls - full_frame_row.mean_detector_calls
                ),
                "extra_processed_area_vs_full_frame": float(
                    best_lambda_row.mean_normalized_cumulative_processed_area
                    - full_frame_row.mean_normalized_cumulative_processed_area
                ),
            },
            "low_lambda_overacting": {
                "lambda_cost": float(low_lambda_row.lambda_cost or 0.0),
                "mean_steps": float(low_lambda_row.mean_steps),
                "mean_normalized_cumulative_processed_area": float(
                    low_lambda_row.mean_normalized_cumulative_processed_area
                ),
                "mean_final_best_iou": float(low_lambda_row.mean_final_best_iou),
            },
            "high_lambda_collapse": {
                "lambda_cost": float(high_lambda_row.lambda_cost or 0.0),
                "mean_steps": float(high_lambda_row.mean_steps),
                "mean_normalized_cumulative_processed_area": float(
                    high_lambda_row.mean_normalized_cumulative_processed_area
                ),
                "mean_final_best_iou": float(high_lambda_row.mean_final_best_iou),
            },
        },
        "selected_examples": {
            "success_case": {
                **success_case,
                "rollouts": {
                    key: {
                        "summary_path": value["summary_path"],
                        "artifacts": value["artifacts"],
                    }
                    for key, value in success_rollouts.items()
                },
            },
            "failure_case": {
                **failure_case,
                "rollouts": {
                    key: {
                        "summary_path": value["summary_path"],
                        "artifacts": value["artifacts"],
                    }
                    for key, value in failure_rollouts.items()
                },
            },
        },
        "outputs": output_artifacts,
    }
    _write_json(output_path, payload)
    return output_path


def _read_episode_results(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an object in {path}, found {type(payload)!r}.")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _format_lambda_key(value: float) -> str:
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    raise SystemExit(main())
