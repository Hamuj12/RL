"""Compare PPO policies, including reward and lambda sweeps, and save report artifacts."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.dataset import YoloDetectionDataset
from env.nbv_env import (
    DEFAULT_STOP_BONUS,
    DEFAULT_STOP_IOU_THRESHOLD,
    ImageSpaceNBVEnv,
    NBV_REWARD_MODES,
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
    REWARD_MODE_SIGNED_DELTA,
    REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
)
from evaluation.baselines import build_baseline_policies
from evaluation.evaluate_policy import evaluate_policy
from plots.compare_results import PolicyAggregate, save_comparison_plots
from policies.ppo_train import PPOTrainingConfig, evaluate_ppo_checkpoint, train_ppo


COMPARISON_POLICIES = (
    "full_frame_stop",
    "random_policy",
    "greedy_top_box_policy",
    "ppo",
)
COMPARISON_FIELDNAMES = [
    "policy_name",
    "mean_episode_return",
    "mean_final_best_iou",
    "mean_steps",
    "mean_normalized_cumulative_processed_area",
    "success_rate_at_iou_threshold",
]
REWARD_ABLATION_FIELDNAMES = [
    "reward_variant",
    "checkpoint_path",
    "mean_episode_return",
    "mean_final_best_iou",
    "mean_steps",
    "mean_normalized_cumulative_processed_area",
    "success_rate_at_iou_threshold",
]
LAMBDA_SWEEP_FIELDNAMES = [
    "lambda_cost",
    "reward_variant",
    "checkpoint_path",
    "mean_episode_return",
    "mean_final_best_iou",
    "mean_steps",
    "mean_normalized_cumulative_processed_area",
    "success_rate_at_iou_threshold",
]
COMPARISON_MODE_BASELINE = "baseline_compare"
COMPARISON_MODE_REWARD_ABLATION = "reward_ablation"
COMPARISON_MODE_LAMBDA_SWEEP = "lambda_sweep"
COMPARISON_MODES = (
    COMPARISON_MODE_BASELINE,
    COMPARISON_MODE_REWARD_ABLATION,
    COMPARISON_MODE_LAMBDA_SWEEP,
)
DEFAULT_OUTPUT_SIZE = (256, 256)
DEFAULT_LAMBDA_COST = 0.1
DEFAULT_LAMBDA_SWEEP_VALUES = (0.02, 0.05, 0.1, 0.2)
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_SUCCESS_IOU_THRESHOLD = 0.5
DEFAULT_PPO_DEVICE = "auto"
DEFAULT_TRAIN_SPLIT = "train"
DEFAULT_REWARD_VARIANTS = (
    REWARD_MODE_CURRENT_POSITIVE_DELTA,
    REWARD_MODE_SIGNED_DELTA,
    REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the comparison workflow."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=COMPARISON_MODES,
        default=COMPARISON_MODE_BASELINE,
        help="Comparison workflow to run.",
    )
    parser.add_argument("--dataset-root", required=True, help="Path to the YOLO dataset root.")
    parser.add_argument(
        "--split",
        default="valid",
        help="Dataset split to evaluate. Supports train, valid, val, and test.",
    )
    parser.add_argument(
        "--train-split",
        default=DEFAULT_TRAIN_SPLIT,
        help="Dataset split used for PPO training in reward-ablation mode.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Detector weights path or model identifier passed to FrozenDetector.",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        default=None,
        help="Path to the trained PPO checkpoint saved by train_ppo.py.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=100,
        help="Number of episodes to evaluate per policy.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum number of actions before truncation.",
    )
    parser.add_argument(
        "--output-size",
        nargs=2,
        type=int,
        default=DEFAULT_OUTPUT_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered crop size for detector inference.",
    )
    parser.add_argument(
        "--lambda-cost",
        type=float,
        default=DEFAULT_LAMBDA_COST,
        help="Crop-area cost coefficient used in the reward.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help="Confidence threshold passed to FrozenDetector.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=NBV_REWARD_MODES,
        default=REWARD_MODE_CURRENT_POSITIVE_DELTA,
        help=(
            "Reward formulation used by the environment in baseline-compare mode and as "
            "the fixed reward variant in lambda-sweep mode unless overridden."
        ),
    )
    parser.add_argument(
        "--reward-variant",
        action="append",
        choices=NBV_REWARD_MODES,
        default=None,
        help=(
            "Reward variant to train in reward-ablation mode. Repeat to override the default "
            "three-variant sweep."
        ),
    )
    parser.add_argument(
        "--lambda-sweep-reward-variant",
        choices=NBV_REWARD_MODES,
        default=REWARD_MODE_CURRENT_POSITIVE_DELTA,
        help="Reward variant held fixed while sweeping lambda_cost in lambda-sweep mode.",
    )
    parser.add_argument(
        "--lambda-value",
        action="append",
        type=float,
        default=None,
        help=(
            "lambda_cost value to train/evaluate in lambda-sweep mode. Repeat to override "
            "the default 0.02, 0.05, 0.1, 0.2 sweep."
        ),
    )
    parser.add_argument(
        "--stop-iou-threshold",
        type=float,
        default=DEFAULT_STOP_IOU_THRESHOLD,
        help="IoU threshold required before the stop bonus is awarded.",
    )
    parser.add_argument(
        "--stop-bonus",
        type=float,
        default=DEFAULT_STOP_BONUS,
        help="Terminal reward bonus used by the stop-bonus reward variant.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional detector inference device such as cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--ppo-device",
        default=DEFAULT_PPO_DEVICE,
        help="Device passed to Stable-Baselines3 PPO, for example auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--success-iou-threshold",
        type=float,
        default=DEFAULT_SUCCESS_IOU_THRESHOLD,
        help="IoU threshold used when computing success rate during evaluation.",
    )
    parser.add_argument("--total-timesteps", type=int, default=5_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help="Optional PPO checkpoint frequency in environment steps.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Stable-Baselines3 verbosity level for reward-ablation training.",
    )
    parser.add_argument(
        "--fixed-indices-file",
        default=None,
        help="Optional JSON file containing a fixed validation subset to reuse.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where evaluation outputs, CSV/JSON summaries, and plots are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed used for fixed episode sampling and policy reproducibility.",
    )
    args = parser.parse_args()
    if args.mode == COMPARISON_MODE_BASELINE and not args.ppo_checkpoint:
        parser.error("--ppo-checkpoint is required when --mode baseline_compare.")
    if args.reward_variant is None:
        args.reward_variant = list(DEFAULT_REWARD_VARIANTS)
    else:
        args.reward_variant = list(dict.fromkeys(args.reward_variant))
    if args.lambda_value is None:
        args.lambda_value = [float(value) for value in DEFAULT_LAMBDA_SWEEP_VALUES]
    else:
        args.lambda_value = list(dict.fromkeys(float(value) for value in args.lambda_value))
    return args


def main() -> int:
    """Run the requested policy-comparison workflow."""

    args = parse_args()
    if args.mode == COMPARISON_MODE_REWARD_ABLATION:
        return _run_reward_ablation(args)
    if args.mode == COMPARISON_MODE_LAMBDA_SWEEP:
        return _run_lambda_sweep(args)
    return _run_baseline_policy_comparison(args)


def _run_baseline_policy_comparison(args: argparse.Namespace) -> int:
    """Run the baseline-vs-PPO comparison workflow."""

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_indices = _resolve_fixed_indices(
        dataset_root=args.dataset_root,
        split=args.split,
        num_episodes=int(args.num_episodes),
        seed=int(args.seed),
        fixed_indices_file=args.fixed_indices_file,
    )
    env_kwargs = _build_env_kwargs(args, split=args.split, reward_mode=args.reward_mode)

    print("Policy comparison")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Split: {YoloDetectionDataset.normalize_split(args.split)}")
    print(f"Model path: {Path(args.model_path).expanduser().resolve()}")
    print(f"PPO checkpoint: {Path(args.ppo_checkpoint).expanduser().resolve()}")
    print(f"Reward mode: {args.reward_mode}")
    print(f"Output directory: {output_dir}")
    print(f"Num episodes: {int(args.num_episodes)}")
    print(f"Max steps: {int(args.max_steps)}")
    print(f"Seed: {int(args.seed)}")

    summaries: list[dict[str, Any]] = []
    policy_output_index: dict[str, dict[str, str]] = {}

    for policy_name in COMPARISON_POLICIES:
        summary_payload = _ensure_policy_evaluation(
            policy_name=policy_name,
            args=args,
            env_kwargs=env_kwargs,
            fixed_indices=fixed_indices,
            output_dir=output_dir,
        )
        summaries.append(summary_payload["summary"])
        policy_output_index[policy_name] = summary_payload["artifacts"]

    comparison_rows = [
        PolicyAggregate.from_mapping(summary).to_row()
        for summary in summaries
    ]
    csv_path = _write_policy_comparison_csv(rows=comparison_rows, output_dir=output_dir)
    plot_paths = save_comparison_plots(comparison_rows, output_dir=output_dir)
    rankings = _build_rankings(comparison_rows)
    summary_json_path = _write_comparison_summary(
        args=args,
        comparison_rows=comparison_rows,
        fixed_indices=fixed_indices,
        output_dir=output_dir,
        csv_path=csv_path,
        plot_paths=plot_paths,
        rankings=rankings,
        per_policy_outputs=policy_output_index,
    )

    _print_rankings(rankings)
    print(f"Saved table: {csv_path}")
    print(f"Saved summary: {summary_json_path}")
    print(f"Saved plot: {plot_paths['iou_vs_area']}")
    print(f"Saved plot: {plot_paths['success_rate_bar']}")
    print(f"Saved plot: {plot_paths['metric_summary']}")
    return 0


def _run_reward_ablation(args: argparse.Namespace) -> int:
    """Train, evaluate, and compare PPO reward variants on one fixed subset."""

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_indices = _resolve_fixed_indices(
        dataset_root=args.dataset_root,
        split=args.split,
        num_episodes=int(args.num_episodes),
        seed=int(args.seed),
        fixed_indices_file=args.fixed_indices_file,
    )
    fixed_indices_path = output_dir / "fixed_validation_indices.json"
    _write_fixed_indices_payload(
        output_path=fixed_indices_path,
        dataset_root=args.dataset_root,
        split=args.split,
        seed=int(args.seed),
        num_episodes=int(args.num_episodes),
        fixed_indices=fixed_indices,
    )

    print("Reward ablation")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Train split: {YoloDetectionDataset.normalize_split(args.train_split)}")
    print(f"Eval split: {YoloDetectionDataset.normalize_split(args.split)}")
    print(f"Model path: {Path(args.model_path).expanduser().resolve()}")
    print(f"Output directory: {output_dir}")
    print(f"Reward variants: {', '.join(args.reward_variant)}")
    print(f"Total timesteps: {int(args.total_timesteps)}")
    print(f"Num episodes: {int(args.num_episodes)}")
    print(f"Max steps: {int(args.max_steps)}")
    print(f"Seed: {int(args.seed)}")
    print(f"Fixed validation indices: {fixed_indices_path}")

    rows: list[dict[str, Any]] = []
    variant_outputs: dict[str, dict[str, str]] = {}
    training_config = _build_training_config(args)

    for reward_variant in args.reward_variant:
        variant_payload = _ensure_reward_variant_outputs(
            reward_variant=reward_variant,
            args=args,
            output_dir=output_dir,
            fixed_indices=fixed_indices,
            training_config=training_config,
        )
        row = variant_payload["row"]
        rows.append(row)
        variant_outputs[reward_variant] = variant_payload["artifacts"]
        print(
            f"{reward_variant}: "
            f"mean_best_iou={float(row['mean_final_best_iou']):.4f} "
            f"success={float(row['success_rate_at_iou_threshold']):.3f} "
            f"mean_steps={float(row['mean_steps']):.2f} "
            f"mean_norm_area={float(row['mean_normalized_cumulative_processed_area']):.4f}"
        )

    csv_path = _write_reward_ablation_csv(rows=rows, output_dir=output_dir)
    plot_path = _save_reward_ablation_plot(
        rows=rows,
        output_path=output_dir / "reward_ablation_plot.png",
    )
    best_row = _select_best_reward_variant(rows)
    best_variant_path = _write_best_reward_variant(
        best_row=best_row,
        output_path=output_dir / "best_reward_variant.txt",
    )
    summary_path = _write_reward_ablation_summary(
        args=args,
        rows=rows,
        fixed_indices=fixed_indices,
        output_dir=output_dir,
        csv_path=csv_path,
        plot_path=plot_path,
        best_variant_path=best_variant_path,
        per_variant_outputs=variant_outputs,
        fixed_indices_path=fixed_indices_path,
    )

    print("Best reward variant")
    print(
        f"  {best_row['reward_variant']} "
        f"(mean_best_iou={float(best_row['mean_final_best_iou']):.4f}, "
        f"mean_norm_area={float(best_row['mean_normalized_cumulative_processed_area']):.4f})"
    )
    print(f"Saved table: {csv_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved best reward variant: {best_variant_path}")
    print(f"Saved summary: {summary_path}")
    return 0


def _run_lambda_sweep(args: argparse.Namespace) -> int:
    """Train, evaluate, and compare one reward variant across lambda_cost values."""

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_indices = _resolve_fixed_indices(
        dataset_root=args.dataset_root,
        split=args.split,
        num_episodes=int(args.num_episodes),
        seed=int(args.seed),
        fixed_indices_file=args.fixed_indices_file,
    )
    fixed_indices_path = output_dir / "fixed_validation_indices.json"
    _write_fixed_indices_payload(
        output_path=fixed_indices_path,
        dataset_root=args.dataset_root,
        split=args.split,
        seed=int(args.seed),
        num_episodes=int(args.num_episodes),
        fixed_indices=fixed_indices,
    )

    print("Lambda-cost sweep")
    print(f"Dataset root: {Path(args.dataset_root).expanduser().resolve()}")
    print(f"Train split: {YoloDetectionDataset.normalize_split(args.train_split)}")
    print(f"Eval split: {YoloDetectionDataset.normalize_split(args.split)}")
    print(f"Model path: {Path(args.model_path).expanduser().resolve()}")
    print(f"Reward variant: {args.lambda_sweep_reward_variant}")
    print(f"Lambda values: {', '.join(_lambda_cost_label(value) for value in args.lambda_value)}")
    print(f"Output directory: {output_dir}")
    print(f"Total timesteps: {int(args.total_timesteps)}")
    print(f"Num episodes: {int(args.num_episodes)}")
    print(f"Max steps: {int(args.max_steps)}")
    print(f"Seed: {int(args.seed)}")
    print(f"Fixed validation indices: {fixed_indices_path}")

    rows: list[dict[str, Any]] = []
    lambda_outputs: dict[str, dict[str, str]] = {}
    training_config = _build_training_config(args)

    for lambda_cost in args.lambda_value:
        lambda_payload = _ensure_lambda_value_outputs(
            reward_variant=str(args.lambda_sweep_reward_variant),
            lambda_cost=float(lambda_cost),
            args=args,
            output_dir=output_dir,
            fixed_indices=fixed_indices,
            training_config=training_config,
        )
        row = lambda_payload["row"]
        rows.append(row)
        lambda_outputs[_lambda_cost_label(lambda_cost)] = lambda_payload["artifacts"]
        print(
            f"lambda={_lambda_cost_label(lambda_cost)}: "
            f"mean_best_iou={float(row['mean_final_best_iou']):.4f} "
            f"success={float(row['success_rate_at_iou_threshold']):.3f} "
            f"mean_steps={float(row['mean_steps']):.2f} "
            f"mean_norm_area={float(row['mean_normalized_cumulative_processed_area']):.4f}"
        )

    csv_path = _write_lambda_sweep_csv(rows=rows, output_dir=output_dir)
    plot_path = _save_lambda_sweep_plot(
        rows=rows,
        output_path=output_dir / "lambda_sweep_plot.png",
        reward_variant=str(args.lambda_sweep_reward_variant),
    )
    best_row = _select_best_lambda(rows)
    best_lambda_path = _write_best_lambda(
        best_row=best_row,
        output_path=output_dir / "best_lambda.txt",
    )
    summary_path = _write_lambda_sweep_summary(
        args=args,
        rows=rows,
        fixed_indices=fixed_indices,
        output_dir=output_dir,
        csv_path=csv_path,
        plot_path=plot_path,
        best_lambda_path=best_lambda_path,
        per_lambda_outputs=lambda_outputs,
        fixed_indices_path=fixed_indices_path,
    )

    print("Best lambda_cost")
    print(
        f"  {_lambda_cost_label(float(best_row['lambda_cost']))} "
        f"(mean_best_iou={float(best_row['mean_final_best_iou']):.4f}, "
        f"mean_norm_area={float(best_row['mean_normalized_cumulative_processed_area']):.4f})"
    )
    print(f"Saved table: {csv_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved best lambda: {best_lambda_path}")
    print(f"Saved summary: {summary_path}")
    return 0


def _build_training_config(args: argparse.Namespace) -> PPOTrainingConfig:
    return PPOTrainingConfig(
        total_timesteps=int(args.total_timesteps),
        learning_rate=float(args.learning_rate),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_range=float(args.clip_range),
        ent_coef=float(args.ent_coef),
        vf_coef=float(args.vf_coef),
        seed=int(args.seed),
        device=str(args.ppo_device),
        verbose=int(args.verbose),
        checkpoint_freq=args.checkpoint_freq,
    )


def _build_env_kwargs(
    args: argparse.Namespace,
    *,
    split: str,
    reward_mode: str,
) -> dict[str, Any]:
    return {
        "dataset_root": args.dataset_root,
        "split": split,
        "model_path": args.model_path,
        "max_steps": int(args.max_steps),
        "output_size": (int(args.output_size[0]), int(args.output_size[1])),
        "lambda_cost": float(args.lambda_cost),
        "conf_threshold": float(args.conf_threshold),
        "reward_mode": str(reward_mode),
        "stop_iou_threshold": float(args.stop_iou_threshold),
        "stop_bonus": float(args.stop_bonus),
        "device": args.device,
        "seed": int(args.seed),
    }


def _resolve_fixed_indices(
    *,
    dataset_root: str | Path,
    split: str,
    num_episodes: int,
    seed: int,
    fixed_indices_file: str | None = None,
) -> list[int]:
    if fixed_indices_file is not None:
        return _load_fixed_indices_file(
            path=Path(fixed_indices_file).expanduser().resolve(),
            num_episodes=num_episodes,
        )
    return _build_fixed_indices(
        dataset_root=dataset_root,
        split=split,
        num_episodes=num_episodes,
        seed=seed,
    )


def _build_fixed_indices(
    *,
    dataset_root: str | Path,
    split: str,
    num_episodes: int,
    seed: int,
) -> list[int]:
    if int(num_episodes) < 1:
        raise ValueError("num_episodes must be positive.")

    dataset = YoloDetectionDataset(dataset_root=dataset_root, split=split, load_images=False)
    dataset_length = len(dataset)
    if dataset_length == 0:
        raise RuntimeError("Comparison requires a non-empty dataset split.")

    rng = np.random.default_rng(int(seed))
    if int(num_episodes) <= dataset_length:
        indices = rng.choice(dataset_length, size=int(num_episodes), replace=False)
    else:
        indices = rng.integers(dataset_length, size=int(num_episodes))
    return [int(index) for index in np.asarray(indices, dtype=np.int64).reshape(-1)]


def _load_fixed_indices_file(*, path: Path, num_episodes: int) -> list[int]:
    payload = _read_json(path)
    if isinstance(payload, list):
        raw_indices = payload
    elif isinstance(payload, dict):
        if "indices" in payload:
            raw_indices = payload["indices"]
        elif "fixed_indices" in payload:
            raw_indices = payload["fixed_indices"]
        else:
            raise ValueError(
                f"Fixed index file {path} must contain either 'indices' or 'fixed_indices'."
            )
    else:
        raise ValueError(f"Unsupported fixed index payload in {path}: {type(payload)!r}")

    normalized = [int(index) for index in raw_indices]
    if len(normalized) < int(num_episodes):
        raise ValueError("fixed_indices_file must provide at least one index per requested episode.")
    return normalized[: int(num_episodes)]


def _write_fixed_indices_payload(
    *,
    output_path: Path,
    dataset_root: str | Path,
    split: str,
    seed: int,
    num_episodes: int,
    fixed_indices: list[int],
) -> None:
    payload = {
        "dataset_root": str(Path(dataset_root).expanduser().resolve()),
        "split": YoloDetectionDataset.normalize_split(split),
        "seed": int(seed),
        "num_episodes": int(num_episodes),
        "indices": [int(index) for index in fixed_indices],
    }
    _write_json(output_path, payload)


def _ensure_policy_evaluation(
    *,
    policy_name: str,
    args: argparse.Namespace,
    env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    output_dir: Path,
) -> dict[str, Any]:
    policy_output_dir = output_dir / "evaluations" / policy_name
    policy_output_dir.mkdir(parents=True, exist_ok=True)

    request_payload = _policy_request_payload(
        policy_name=policy_name,
        args=args,
        env_kwargs=env_kwargs,
        fixed_indices=fixed_indices,
        policy_output_dir=policy_output_dir,
    )
    request_path = policy_output_dir / "evaluation_request.json"
    summary_path = policy_output_dir / "summary.json"
    episode_results_path = policy_output_dir / "episode_results.csv"

    if _can_reuse_evaluation(
        request_path=request_path,
        summary_path=summary_path,
        episode_results_path=episode_results_path,
        expected_request=request_payload,
    ):
        print(f"Reusing cached evaluation for {policy_name}: {summary_path}")
    else:
        print(f"Running evaluation for {policy_name}...")
        if policy_name == "ppo":
            evaluate_ppo_checkpoint(
                env_kwargs=env_kwargs,
                checkpoint_path=args.ppo_checkpoint,
                num_episodes=int(args.num_episodes),
                fixed_indices=fixed_indices,
                seed=int(args.seed),
                success_iou_threshold=float(args.success_iou_threshold),
                output_dir=policy_output_dir,
                deterministic=True,
                policy_name=policy_name,
                device=str(args.ppo_device),
            )
        else:
            baseline_policies = build_baseline_policies(seed=int(args.seed))
            evaluate_policy(
                env_kwargs,
                baseline_policies[policy_name],
                num_episodes=int(args.num_episodes),
                fixed_indices=fixed_indices,
                seed=int(args.seed),
                success_iou_threshold=float(args.success_iou_threshold),
                output_dir=policy_output_dir,
                policy_name=policy_name,
                env_class=ImageSpaceNBVEnv,
            )
        _write_json(request_path, request_payload)

    summary = _read_json(summary_path)
    return {
        "summary": summary,
        "artifacts": {
            "summary_path": str(summary_path),
            "episode_results_path": str(episode_results_path),
            "request_path": str(request_path),
        },
    }


def _ensure_reward_variant_outputs(
    *,
    reward_variant: str,
    args: argparse.Namespace,
    output_dir: Path,
    fixed_indices: list[int],
    training_config: PPOTrainingConfig,
) -> dict[str, Any]:
    variant_output_dir = output_dir / "variants" / reward_variant
    train_output_dir = variant_output_dir / "train"
    eval_output_dir = variant_output_dir / "eval"
    train_output_dir.mkdir(parents=True, exist_ok=True)
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    train_env_kwargs = _build_env_kwargs(
        args,
        split=args.train_split,
        reward_mode=reward_variant,
    )
    eval_env_kwargs = _build_env_kwargs(
        args,
        split=args.split,
        reward_mode=reward_variant,
    )

    checkpoint_path = _ensure_reward_variant_training(
        reward_variant=reward_variant,
        train_env_kwargs=train_env_kwargs,
        training_config=training_config,
        train_output_dir=train_output_dir,
    )
    evaluation_summary = _ensure_reward_variant_evaluation(
        reward_variant=reward_variant,
        args=args,
        eval_env_kwargs=eval_env_kwargs,
        fixed_indices=fixed_indices,
        checkpoint_path=checkpoint_path,
        eval_output_dir=eval_output_dir,
    )

    return {
        "row": {
            "reward_variant": reward_variant,
            "checkpoint_path": str(checkpoint_path),
            "mean_episode_return": float(evaluation_summary["mean_episode_return"]),
            "mean_final_best_iou": float(evaluation_summary["mean_final_best_iou"]),
            "mean_steps": float(evaluation_summary["mean_steps"]),
            "mean_normalized_cumulative_processed_area": float(
                evaluation_summary["mean_normalized_cumulative_processed_area"]
            ),
            "success_rate_at_iou_threshold": float(
                evaluation_summary["success_rate_at_iou_threshold"]
            ),
        },
        "artifacts": {
            "train_output_dir": str(train_output_dir),
            "eval_output_dir": str(eval_output_dir),
            "checkpoint_path": str(checkpoint_path),
            "training_metadata_path": str(train_output_dir / "training_metadata.json"),
            "evaluation_summary_path": str(eval_output_dir / "summary.json"),
            "episode_results_path": str(eval_output_dir / "episode_results.csv"),
        },
    }


def _ensure_lambda_value_outputs(
    *,
    reward_variant: str,
    lambda_cost: float,
    args: argparse.Namespace,
    output_dir: Path,
    fixed_indices: list[int],
    training_config: PPOTrainingConfig,
) -> dict[str, Any]:
    lambda_output_dir = output_dir / "lambdas" / _lambda_cost_slug(lambda_cost)
    train_output_dir = lambda_output_dir / "train"
    eval_output_dir = lambda_output_dir / "eval"
    train_output_dir.mkdir(parents=True, exist_ok=True)
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    train_env_kwargs = _build_env_kwargs(
        args,
        split=args.train_split,
        reward_mode=reward_variant,
    )
    train_env_kwargs["lambda_cost"] = float(lambda_cost)
    eval_env_kwargs = _build_env_kwargs(
        args,
        split=args.split,
        reward_mode=reward_variant,
    )
    eval_env_kwargs["lambda_cost"] = float(lambda_cost)

    checkpoint_path = _ensure_lambda_training(
        reward_variant=reward_variant,
        lambda_cost=float(lambda_cost),
        train_env_kwargs=train_env_kwargs,
        training_config=training_config,
        train_output_dir=train_output_dir,
    )
    evaluation_summary = _ensure_lambda_evaluation(
        reward_variant=reward_variant,
        lambda_cost=float(lambda_cost),
        args=args,
        eval_env_kwargs=eval_env_kwargs,
        fixed_indices=fixed_indices,
        checkpoint_path=checkpoint_path,
        eval_output_dir=eval_output_dir,
    )

    return {
        "row": {
            "lambda_cost": float(lambda_cost),
            "reward_variant": reward_variant,
            "checkpoint_path": str(checkpoint_path),
            "mean_episode_return": float(evaluation_summary["mean_episode_return"]),
            "mean_final_best_iou": float(evaluation_summary["mean_final_best_iou"]),
            "mean_steps": float(evaluation_summary["mean_steps"]),
            "mean_normalized_cumulative_processed_area": float(
                evaluation_summary["mean_normalized_cumulative_processed_area"]
            ),
            "success_rate_at_iou_threshold": float(
                evaluation_summary["success_rate_at_iou_threshold"]
            ),
        },
        "artifacts": {
            "train_output_dir": str(train_output_dir),
            "eval_output_dir": str(eval_output_dir),
            "checkpoint_path": str(checkpoint_path),
            "training_metadata_path": str(train_output_dir / "training_metadata.json"),
            "evaluation_summary_path": str(eval_output_dir / "summary.json"),
            "episode_results_path": str(eval_output_dir / "episode_results.csv"),
        },
    }


def _ensure_reward_variant_training(
    *,
    reward_variant: str,
    train_env_kwargs: dict[str, Any],
    training_config: PPOTrainingConfig,
    train_output_dir: Path,
) -> Path:
    request_payload = {
        "reward_variant": reward_variant,
        "env_kwargs": _json_ready_env_kwargs(train_env_kwargs),
        "training_config": asdict(training_config),
        "train_output_dir": str(train_output_dir),
    }
    request_path = train_output_dir / "training_request.json"
    metadata_path = train_output_dir / "training_metadata.json"
    checkpoint_path = train_output_dir / "ppo_model.zip"

    if _can_reuse_training(
        request_path=request_path,
        metadata_path=metadata_path,
        checkpoint_path=checkpoint_path,
        expected_request=request_payload,
    ):
        print(f"Reusing cached training for {reward_variant}: {checkpoint_path}")
        return checkpoint_path

    print(f"Training PPO for {reward_variant}...")
    training_result = train_ppo(
        env_kwargs=train_env_kwargs,
        output_dir=train_output_dir,
        training_config=training_config,
    )
    _write_json(request_path, request_payload)
    return training_result.model_path


def _ensure_lambda_training(
    *,
    reward_variant: str,
    lambda_cost: float,
    train_env_kwargs: dict[str, Any],
    training_config: PPOTrainingConfig,
    train_output_dir: Path,
) -> Path:
    request_payload = {
        "reward_variant": reward_variant,
        "lambda_cost": float(lambda_cost),
        "env_kwargs": _json_ready_env_kwargs(train_env_kwargs),
        "training_config": asdict(training_config),
        "train_output_dir": str(train_output_dir),
    }
    request_path = train_output_dir / "training_request.json"
    metadata_path = train_output_dir / "training_metadata.json"
    checkpoint_path = train_output_dir / "ppo_model.zip"

    if _can_reuse_training(
        request_path=request_path,
        metadata_path=metadata_path,
        checkpoint_path=checkpoint_path,
        expected_request=request_payload,
    ):
        print(
            f"Reusing cached training for {reward_variant} "
            f"(lambda={_lambda_cost_label(lambda_cost)}): {checkpoint_path}"
        )
        return checkpoint_path

    print(
        f"Training PPO for {reward_variant} "
        f"(lambda={_lambda_cost_label(lambda_cost)})..."
    )
    training_result = train_ppo(
        env_kwargs=train_env_kwargs,
        output_dir=train_output_dir,
        training_config=training_config,
    )
    _write_json(request_path, request_payload)
    return training_result.model_path


def _ensure_reward_variant_evaluation(
    *,
    reward_variant: str,
    args: argparse.Namespace,
    eval_env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    checkpoint_path: Path,
    eval_output_dir: Path,
) -> dict[str, Any]:
    request_payload = {
        "policy_name": reward_variant,
        "reward_variant": reward_variant,
        "checkpoint_path": str(checkpoint_path),
        "num_episodes": int(args.num_episodes),
        "seed": int(args.seed),
        "success_iou_threshold": float(args.success_iou_threshold),
        "ppo_device": str(args.ppo_device),
        "fixed_indices": [int(index) for index in fixed_indices],
        "env_kwargs": _json_ready_env_kwargs(eval_env_kwargs),
        "eval_output_dir": str(eval_output_dir),
    }
    request_path = eval_output_dir / "evaluation_request.json"
    summary_path = eval_output_dir / "summary.json"
    episode_results_path = eval_output_dir / "episode_results.csv"

    if _can_reuse_evaluation(
        request_path=request_path,
        summary_path=summary_path,
        episode_results_path=episode_results_path,
        expected_request=request_payload,
    ):
        print(f"Reusing cached evaluation for {reward_variant}: {summary_path}")
    else:
        print(f"Evaluating PPO for {reward_variant}...")
        evaluate_ppo_checkpoint(
            env_kwargs=eval_env_kwargs,
            checkpoint_path=checkpoint_path,
            num_episodes=int(args.num_episodes),
            fixed_indices=fixed_indices,
            seed=int(args.seed),
            success_iou_threshold=float(args.success_iou_threshold),
            output_dir=eval_output_dir,
            deterministic=True,
            policy_name=reward_variant,
            device=str(args.ppo_device),
        )
        _write_json(request_path, request_payload)

    summary = _read_json(summary_path)
    return summary


def _ensure_lambda_evaluation(
    *,
    reward_variant: str,
    lambda_cost: float,
    args: argparse.Namespace,
    eval_env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    checkpoint_path: Path,
    eval_output_dir: Path,
) -> dict[str, Any]:
    policy_name = _lambda_policy_name(reward_variant, lambda_cost)
    request_payload = {
        "policy_name": policy_name,
        "reward_variant": reward_variant,
        "lambda_cost": float(lambda_cost),
        "checkpoint_path": str(checkpoint_path),
        "num_episodes": int(args.num_episodes),
        "seed": int(args.seed),
        "success_iou_threshold": float(args.success_iou_threshold),
        "ppo_device": str(args.ppo_device),
        "fixed_indices": [int(index) for index in fixed_indices],
        "env_kwargs": _json_ready_env_kwargs(eval_env_kwargs),
        "eval_output_dir": str(eval_output_dir),
    }
    request_path = eval_output_dir / "evaluation_request.json"
    summary_path = eval_output_dir / "summary.json"
    episode_results_path = eval_output_dir / "episode_results.csv"

    if _can_reuse_evaluation(
        request_path=request_path,
        summary_path=summary_path,
        episode_results_path=episode_results_path,
        expected_request=request_payload,
    ):
        print(
            f"Reusing cached evaluation for {reward_variant} "
            f"(lambda={_lambda_cost_label(lambda_cost)}): {summary_path}"
        )
    else:
        print(
            f"Evaluating PPO for {reward_variant} "
            f"(lambda={_lambda_cost_label(lambda_cost)})..."
        )
        evaluate_ppo_checkpoint(
            env_kwargs=eval_env_kwargs,
            checkpoint_path=checkpoint_path,
            num_episodes=int(args.num_episodes),
            fixed_indices=fixed_indices,
            seed=int(args.seed),
            success_iou_threshold=float(args.success_iou_threshold),
            output_dir=eval_output_dir,
            deterministic=True,
            policy_name=policy_name,
            device=str(args.ppo_device),
        )
        _write_json(request_path, request_payload)

    summary = _read_json(summary_path)
    return summary


def _policy_request_payload(
    *,
    policy_name: str,
    args: argparse.Namespace,
    env_kwargs: dict[str, Any],
    fixed_indices: list[int],
    policy_output_dir: Path,
) -> dict[str, Any]:
    payload = {
        "policy_name": policy_name,
        "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
        "split": YoloDetectionDataset.normalize_split(args.split),
        "model_path": str(Path(args.model_path).expanduser().resolve()),
        "num_episodes": int(args.num_episodes),
        "max_steps": int(args.max_steps),
        "seed": int(args.seed),
        "success_iou_threshold": float(args.success_iou_threshold),
        "ppo_checkpoint": (
            str(Path(args.ppo_checkpoint).expanduser().resolve()) if policy_name == "ppo" else None
        ),
        "ppo_device": str(args.ppo_device),
        "env_kwargs": _json_ready_env_kwargs(env_kwargs),
        "fixed_indices": [int(index) for index in fixed_indices],
        "policy_output_dir": str(policy_output_dir),
    }
    return payload


def _can_reuse_training(
    *,
    request_path: Path,
    metadata_path: Path,
    checkpoint_path: Path,
    expected_request: dict[str, Any],
) -> bool:
    if not request_path.exists() or not metadata_path.exists() or not checkpoint_path.exists():
        return False

    try:
        request_payload = _read_json(request_path)
        metadata_payload = _read_json(metadata_path)
    except (OSError, json.JSONDecodeError):
        return False

    if request_payload != expected_request:
        return False
    return str(metadata_payload.get("checkpoint_path", "")) == str(checkpoint_path)


def _can_reuse_evaluation(
    *,
    request_path: Path,
    summary_path: Path,
    episode_results_path: Path,
    expected_request: dict[str, Any],
) -> bool:
    if not request_path.exists() or not summary_path.exists() or not episode_results_path.exists():
        return False

    try:
        request_payload = _read_json(request_path)
        summary_payload = _read_json(summary_path)
    except (OSError, json.JSONDecodeError):
        return False

    if request_payload != expected_request:
        return False
    return str(summary_payload.get("policy_name", "")) == str(expected_request["policy_name"])


def _write_policy_comparison_csv(
    *,
    rows: list[dict[str, float | str]],
    output_dir: Path,
) -> Path:
    output_path = output_dir / "policy_comparison.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _write_reward_ablation_csv(*, rows: list[dict[str, Any]], output_dir: Path) -> Path:
    output_path = output_dir / "reward_ablation_summary.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REWARD_ABLATION_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _write_lambda_sweep_csv(*, rows: list[dict[str, Any]], output_dir: Path) -> Path:
    output_path = output_dir / "lambda_sweep_summary.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LAMBDA_SWEEP_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _build_rankings(
    rows: list[dict[str, float | str]],
) -> dict[str, list[dict[str, float | int | str]]]:
    by_iou = _rank_rows(
        rows=rows,
        metric_name="mean_final_best_iou",
        higher_is_better=True,
    )
    by_area = _rank_rows(
        rows=rows,
        metric_name="mean_normalized_cumulative_processed_area",
        higher_is_better=False,
    )
    return {
        "mean_final_best_iou": by_iou,
        "mean_normalized_cumulative_processed_area": by_area,
    }


def _rank_rows(
    *,
    rows: list[dict[str, float | str]],
    metric_name: str,
    higher_is_better: bool,
) -> list[dict[str, float | int | str]]:
    ranked_rows = sorted(
        rows,
        key=lambda row: float(row[metric_name]),
        reverse=bool(higher_is_better),
    )
    return [
        {
            "rank": rank_index,
            "policy_name": str(row["policy_name"]),
            "metric": metric_name,
            "value": float(row[metric_name]),
            "higher_is_better": bool(higher_is_better),
        }
        for rank_index, row in enumerate(ranked_rows, start=1)
    ]


def _save_reward_ablation_plot(*, rows: list[dict[str, Any]], output_path: Path) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered_rows = [
        next(row for row in rows if str(row["reward_variant"]) == reward_variant)
        for reward_variant in DEFAULT_REWARD_VARIANTS
        if any(str(row["reward_variant"]) == reward_variant for row in rows)
    ]
    labels = [_reward_variant_label(str(row["reward_variant"])) for row in ordered_rows]
    colors = _cycled_colors(len(ordered_rows))
    x_positions = np.arange(len(ordered_rows), dtype=np.int64)

    metric_specs = (
        (
            "Mean final best IoU",
            [float(row["mean_final_best_iou"]) for row in ordered_rows],
            (0.0, 1.05),
            "{:.3f}",
        ),
        (
            "Success rate",
            [float(row["success_rate_at_iou_threshold"]) for row in ordered_rows],
            (0.0, 1.05),
            "{:.3f}",
        ),
        (
            "Mean steps",
            [float(row["mean_steps"]) for row in ordered_rows],
            None,
            "{:.2f}",
        ),
        (
            "Mean normalized processed area",
            [float(row["mean_normalized_cumulative_processed_area"]) for row in ordered_rows],
            None,
            "{:.3f}",
        ),
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    for ax, (title, values, y_limits, value_format) in zip(
        axes.reshape(-1),
        metric_specs,
        strict=True,
    ):
        bars = ax.bar(x_positions, values, color=colors)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + (bar.get_width() / 2.0),
                float(bar.get_height()),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=8,
                clip_on=False,
            )
        ax.set_title(title)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=12)
        ax.grid(True, axis="y", alpha=0.3)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        else:
            upper_bound = max(values) if values else 1.0
            ax.set_ylim(0.0, upper_bound * 1.15 if upper_bound > 0.0 else 1.0)

    fig.suptitle("PPO reward ablation", fontsize=14)
    fig.savefig(resolved_output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def _save_lambda_sweep_plot(
    *,
    rows: list[dict[str, Any]],
    output_path: Path,
    reward_variant: str,
) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered_rows = sorted(rows, key=lambda row: float(row["lambda_cost"]))
    lambda_values = np.asarray(
        [float(row["lambda_cost"]) for row in ordered_rows],
        dtype=np.float64,
    )
    metric_specs = (
        (
            "Mean final best IoU",
            [float(row["mean_final_best_iou"]) for row in ordered_rows],
            (0.0, 1.05),
            "{:.3f}",
            "C0",
        ),
        (
            "Success rate",
            [float(row["success_rate_at_iou_threshold"]) for row in ordered_rows],
            (0.0, 1.05),
            "{:.3f}",
            "C1",
        ),
        (
            "Mean steps",
            [float(row["mean_steps"]) for row in ordered_rows],
            None,
            "{:.2f}",
            "C2",
        ),
        (
            "Mean normalized processed area",
            [float(row["mean_normalized_cumulative_processed_area"]) for row in ordered_rows],
            None,
            "{:.3f}",
            "C3",
        ),
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    for ax, (title, values, y_limits, value_format, color) in zip(
        axes.reshape(-1),
        metric_specs,
        strict=True,
    ):
        ax.plot(lambda_values, values, color=color, marker="o", linewidth=2.0)
        for lambda_cost, value in zip(lambda_values, values, strict=True):
            ax.text(
                float(lambda_cost),
                float(value),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=8,
                clip_on=False,
            )
        ax.set_title(title)
        ax.set_xlabel("lambda_cost")
        ax.set_xticks(lambda_values)
        ax.set_xticklabels([_lambda_cost_label(value) for value in lambda_values])
        ax.grid(True, alpha=0.3)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        else:
            upper_bound = max(values) if values else 1.0
            ax.set_ylim(0.0, upper_bound * 1.15 if upper_bound > 0.0 else 1.0)

    fig.suptitle(f"PPO lambda_cost sweep ({reward_variant.replace('_', ' ')})", fontsize=14)
    fig.savefig(resolved_output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return resolved_output_path


def _select_best_reward_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        rows,
        key=lambda row: (
            -float(row["mean_final_best_iou"]),
            float(row["mean_normalized_cumulative_processed_area"]),
            str(row["reward_variant"]),
        ),
    )


def _select_best_lambda(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        rows,
        key=lambda row: (
            -float(row["mean_final_best_iou"]),
            float(row["mean_normalized_cumulative_processed_area"]),
            float(row["lambda_cost"]),
        ),
    )


def _write_best_reward_variant(*, best_row: dict[str, Any], output_path: Path) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"reward_variant: {best_row['reward_variant']}",
        f"checkpoint_path: {best_row['checkpoint_path']}",
        f"mean_episode_return: {float(best_row['mean_episode_return']):.6f}",
        f"mean_final_best_iou: {float(best_row['mean_final_best_iou']):.6f}",
        f"mean_steps: {float(best_row['mean_steps']):.6f}",
        (
            "mean_normalized_cumulative_processed_area: "
            f"{float(best_row['mean_normalized_cumulative_processed_area']):.6f}"
        ),
        (
            "success_rate_at_iou_threshold: "
            f"{float(best_row['success_rate_at_iou_threshold']):.6f}"
        ),
        (
            "selection_rule: highest mean_final_best_iou, then lower "
            "mean_normalized_cumulative_processed_area"
        ),
    ]
    resolved_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return resolved_output_path


def _write_best_lambda(*, best_row: dict[str, Any], output_path: Path) -> Path:
    resolved_output_path = output_path.expanduser().resolve()
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"reward_variant: {best_row['reward_variant']}",
        f"lambda_cost: {float(best_row['lambda_cost']):.6f}",
        f"checkpoint_path: {best_row['checkpoint_path']}",
        f"mean_episode_return: {float(best_row['mean_episode_return']):.6f}",
        f"mean_final_best_iou: {float(best_row['mean_final_best_iou']):.6f}",
        f"mean_steps: {float(best_row['mean_steps']):.6f}",
        (
            "mean_normalized_cumulative_processed_area: "
            f"{float(best_row['mean_normalized_cumulative_processed_area']):.6f}"
        ),
        (
            "success_rate_at_iou_threshold: "
            f"{float(best_row['success_rate_at_iou_threshold']):.6f}"
        ),
        (
            "selection_rule: highest mean_final_best_iou, then lower "
            "mean_normalized_cumulative_processed_area, then lower lambda_cost"
        ),
    ]
    resolved_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return resolved_output_path


def _write_comparison_summary(
    *,
    args: argparse.Namespace,
    comparison_rows: list[dict[str, float | str]],
    fixed_indices: list[int],
    output_dir: Path,
    csv_path: Path,
    plot_paths: dict[str, Path],
    rankings: dict[str, list[dict[str, float | int | str]]],
    per_policy_outputs: dict[str, dict[str, str]],
) -> Path:
    summary_path = output_dir / "comparison_summary.json"
    payload = {
        "comparison_policies": list(COMPARISON_POLICIES),
        "config": {
            "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
            "split": YoloDetectionDataset.normalize_split(args.split),
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "ppo_checkpoint": str(Path(args.ppo_checkpoint).expanduser().resolve()),
            "num_episodes": int(args.num_episodes),
            "max_steps": int(args.max_steps),
            "seed": int(args.seed),
            "output_dir": str(output_dir),
            "success_iou_threshold": float(args.success_iou_threshold),
            "output_size": [int(value) for value in tuple(args.output_size)],
            "lambda_cost": float(args.lambda_cost),
            "conf_threshold": float(args.conf_threshold),
            "reward_mode": str(args.reward_mode),
            "stop_iou_threshold": float(args.stop_iou_threshold),
            "stop_bonus": float(args.stop_bonus),
            "ppo_device": str(args.ppo_device),
            "device": args.device,
        },
        "fixed_indices": [int(index) for index in fixed_indices],
        "aggregate_results": comparison_rows,
        "rankings": rankings,
        "artifacts": {
            "policy_comparison_csv": str(csv_path),
            "iou_vs_area_png": str(plot_paths["iou_vs_area"]),
            "success_rate_bar_png": str(plot_paths["success_rate_bar"]),
            "metric_summary_png": str(plot_paths["metric_summary"]),
            "per_policy_outputs": per_policy_outputs,
        },
    }
    _write_json(summary_path, payload)
    return summary_path


def _write_reward_ablation_summary(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    fixed_indices: list[int],
    output_dir: Path,
    csv_path: Path,
    plot_path: Path,
    best_variant_path: Path,
    per_variant_outputs: dict[str, dict[str, str]],
    fixed_indices_path: Path,
) -> Path:
    summary_path = output_dir / "reward_ablation_summary.json"
    payload = {
        "config": {
            "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
            "train_split": YoloDetectionDataset.normalize_split(args.train_split),
            "eval_split": YoloDetectionDataset.normalize_split(args.split),
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "reward_variants": [str(value) for value in args.reward_variant],
            "num_episodes": int(args.num_episodes),
            "max_steps": int(args.max_steps),
            "seed": int(args.seed),
            "output_dir": str(output_dir),
            "success_iou_threshold": float(args.success_iou_threshold),
            "output_size": [int(value) for value in tuple(args.output_size)],
            "lambda_cost": float(args.lambda_cost),
            "conf_threshold": float(args.conf_threshold),
            "stop_iou_threshold": float(args.stop_iou_threshold),
            "stop_bonus": float(args.stop_bonus),
            "device": args.device,
            "ppo_device": str(args.ppo_device),
            "training_config": asdict(_build_training_config(args)),
        },
        "fixed_indices": [int(index) for index in fixed_indices],
        "rows": rows,
        "artifacts": {
            "fixed_validation_indices_json": str(fixed_indices_path),
            "reward_ablation_summary_csv": str(csv_path),
            "reward_ablation_plot_png": str(plot_path),
            "best_reward_variant_txt": str(best_variant_path),
            "per_variant_outputs": per_variant_outputs,
        },
    }
    _write_json(summary_path, payload)
    return summary_path


def _write_lambda_sweep_summary(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    fixed_indices: list[int],
    output_dir: Path,
    csv_path: Path,
    plot_path: Path,
    best_lambda_path: Path,
    per_lambda_outputs: dict[str, dict[str, str]],
    fixed_indices_path: Path,
) -> Path:
    summary_path = output_dir / "lambda_sweep_summary.json"
    payload = {
        "config": {
            "dataset_root": str(Path(args.dataset_root).expanduser().resolve()),
            "train_split": YoloDetectionDataset.normalize_split(args.train_split),
            "eval_split": YoloDetectionDataset.normalize_split(args.split),
            "model_path": str(Path(args.model_path).expanduser().resolve()),
            "reward_variant": str(args.lambda_sweep_reward_variant),
            "lambda_values": [float(value) for value in args.lambda_value],
            "num_episodes": int(args.num_episodes),
            "max_steps": int(args.max_steps),
            "seed": int(args.seed),
            "output_dir": str(output_dir),
            "success_iou_threshold": float(args.success_iou_threshold),
            "output_size": [int(value) for value in tuple(args.output_size)],
            "conf_threshold": float(args.conf_threshold),
            "stop_iou_threshold": float(args.stop_iou_threshold),
            "stop_bonus": float(args.stop_bonus),
            "device": args.device,
            "ppo_device": str(args.ppo_device),
            "training_config": asdict(_build_training_config(args)),
        },
        "fixed_indices": [int(index) for index in fixed_indices],
        "rows": rows,
        "artifacts": {
            "fixed_validation_indices_json": str(fixed_indices_path),
            "lambda_sweep_summary_csv": str(csv_path),
            "lambda_sweep_plot_png": str(plot_path),
            "best_lambda_txt": str(best_lambda_path),
            "per_lambda_outputs": per_lambda_outputs,
        },
    }
    _write_json(summary_path, payload)
    return summary_path


def _json_ready_env_kwargs(env_kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_root": str(Path(str(env_kwargs["dataset_root"])).expanduser().resolve()),
        "split": YoloDetectionDataset.normalize_split(str(env_kwargs["split"])),
        "model_path": str(Path(str(env_kwargs["model_path"])).expanduser().resolve()),
        "max_steps": int(env_kwargs["max_steps"]),
        "output_size": [int(value) for value in tuple(env_kwargs["output_size"])],
        "lambda_cost": float(env_kwargs["lambda_cost"]),
        "conf_threshold": float(env_kwargs["conf_threshold"]),
        "reward_mode": str(env_kwargs["reward_mode"]),
        "stop_iou_threshold": float(env_kwargs["stop_iou_threshold"]),
        "stop_bonus": float(env_kwargs["stop_bonus"]),
        "device": env_kwargs["device"],
        "seed": int(env_kwargs["seed"]),
    }


def _reward_variant_label(reward_variant: str) -> str:
    if reward_variant == REWARD_MODE_CURRENT_POSITIVE_DELTA:
        return "current\npositive delta"
    if reward_variant == REWARD_MODE_SIGNED_DELTA:
        return "signed\ndelta"
    if reward_variant == REWARD_MODE_SIGNED_DELTA_PLUS_STOP_BONUS:
        return "signed delta\n+ stop bonus"
    return reward_variant.replace("_", "\n")


def _lambda_cost_label(lambda_cost: float) -> str:
    return format(float(lambda_cost), ".12g")


def _lambda_cost_slug(lambda_cost: float) -> str:
    return f"lambda_{_lambda_cost_label(lambda_cost).replace('-', 'neg_').replace('.', '_')}"


def _lambda_policy_name(reward_variant: str, lambda_cost: float) -> str:
    token = _lambda_cost_label(lambda_cost).replace("-", "neg_").replace(".", "p")
    return f"{reward_variant}_lambda_{token}"


def _cycled_colors(count: int) -> list[str]:
    colors = list(plt.rcParams["axes.prop_cycle"].by_key().get("color", ()))
    if not colors:
        colors = ["C0", "C1", "C2", "C3"]
    return [colors[index % len(colors)] for index in range(count)]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _print_rankings(rankings: dict[str, list[dict[str, float | int | str]]]) -> None:
    print("Ranking by mean_final_best_iou (higher is better)")
    for row in rankings["mean_final_best_iou"]:
        print(f"  {int(row['rank'])}. {row['policy_name']}: {float(row['value']):.4f}")

    print("Ranking by mean_normalized_cumulative_processed_area (lower is better)")
    for row in rankings["mean_normalized_cumulative_processed_area"]:
        print(f"  {int(row['rank'])}. {row['policy_name']}: {float(row['value']):.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
